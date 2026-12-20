"""Pay the projection that feeds the exact V-retention comparison."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from check_attention_shared_zero_release import (
    ACCUMULATORS, ISSUE, PRIORITIES, QUERIES, ROOT, SCORE_LANES,
    SWITCH, Trace, VALUE_WIDTH, WORD, ceil_div,
)


SUPPORT = ROOT / "reports/statistics/2026-12-20-attention-rank-reader-retention/result.json"
GEOMETRY = ROOT / "models/dinov3-small/geometry-2026-11-23.json"
PROJECTION_K = 64
BACKING_PORT = 128


def peak(trace, ranges):
    events = []
    for birth, death, size in ranges:
        start, end = trace[birth][0], trace[death][1]
        assert start < end
        events.extend(((start, 1, size), (end, 0, -size)))
    live = high = 0
    for _, _, change in sorted(events):
        live += change
        assert live >= 0
        high = max(high, live)
    assert live == 0
    return high


def replay(counts, width, modes, zero, policy, *, observe=False, interleave=True, sibling=False,
           audit=False):
    """Emit matched Q, K and V roles into a paid head-level attention cut."""
    cal = Trace()
    cal.rates["backing"] = BACKING_PORT
    weights = cal.add("argument", 3 * width * VALUE_WIDTH * WORD, "qkv_weight_load")
    matrix, role = None, None
    local_k, local_v, global_v = [], [], []

    def issue(kind, ticks, *dependencies):
        nonlocal matrix, role
        if role is not None and role != kind:
            matrix = cal.add("matrix", 0, "change_context", matrix, *dependencies, ticks=SWITCH)
        matrix = cal.add("matrix", 0, kind, matrix, *dependencies, ticks=ticks)
        role = kind
        return matrix

    def project(kind, rows, columns, after):
        # The same immutable input X and resident weights feed packed
        # and split branches. Each new transaction rereads X.
        words = rows * width
        inp = cal.add("argument", words * WORD, "projection_input", weights, after)
        op = issue("projection", rows * ceil_div(width, PROJECTION_K) * ISSUE, inp)
        out = cal.add("value", rows * columns * WORD, kind, op)
        return out

    def rotate(rows, *dependencies):
        return cal.add("vector", 0, "rope", *dependencies, ticks=ceil_div(2 * rows * VALUE_WIDTH, SCORE_LANES))

    q = project("q_write", QUERIES, VALUE_WIDTH, None)
    ready_q = rotate(QUERIES, q)
    produced, qks = [], []
    source = q

    def score_panel(k, keys):
        amount = keys * VALUE_WIDTH * WORD
        prepared = rotate(keys, k)
        read = cal.add("value", amount, "k_read", prepared, ready_q)
        cal.exclusive_accesses[read] = ("argument",)
        qks.append(issue("qk", QUERIES * ISSUE, read))
        local_k.append((k, read, amount))
        return qks[-1]

    # The capacity of the projection scratch is fixed. Lag the next
    # input stage behind the previous publication, never its reader.
    for keys, mode in zip(counts, modes, strict=True):
        size = keys * VALUE_WIDTH * WORD
        k = project("key_write", keys, VALUE_WIDTH, source)
        v = None
        stored = None
        if mode != "late":
            # Use the same modeled N128 issue for K64 and V64 columns.
            # The column groups retire as two ordered result stores.
            v = cal.add("value", size, "value_write", k)
            if mode == "backed":
                stored = cal.add("backing", size, "v_park", v)
                cal.exclusive_accesses[stored] = ("value",)
                local_v.append((v, stored, size))
        produced.append((k, v, stored))
        source = stored if stored is not None else (v if v is not None else k)
        if interleave:
            score_panel(k, keys)

    if not interleave:
        for (k, _, _), keys in zip(produced, counts, strict=True):
            # Full projection barrier. Reindexing QK cannot create a
            # score or a last-reader fact before that barrier.
            score_panel(cal.join(k, source), keys)
            local_k[-1] = (k, local_k[-1][1], local_k[-1][2])
    root = cal.add("vector", 0, "row_max_and_sum", *qks,
                   ticks=ceil_div(2 * sum(counts) * QUERIES, SCORE_LANES))
    p = root
    gates = []
    for keys in counts:
        p = cal.add("vector", 0, "normalized_p", p, ticks=ceil_div(QUERIES * keys, SCORE_LANES))
        if observe:
            p = cal.add("vector", 0, "zero_support", p, ticks=1)
        gates.append(p)

    final_v = []
    for i, (keys, mode, (_, original, parked)) in enumerate(zip(counts, modes, produced, strict=True)):
        size = keys * VALUE_WIDTH * WORD
        gate = gates[i]
        skip = i in zero
        if skip and not sibling:
            if mode == "local":
                local_v.append((original, cal.join(original, gate), size))
            if mode == "backed":
                global_v.append((parked, cal.join(parked, gate), size))
            final_v.append(gate)
            continue
        if mode == "late":
            original = project("value_write", keys, VALUE_WIDTH, cal.join(source, gate, matrix))
            source = original
        if mode == "backed":
            original = cal.add("backing", size, "v_restore", parked, gate, matrix)
            cal.exclusive_accesses[original] = ("value",)
            global_v.append((parked, original, size))
        if skip:
            end = cal.join(original, gate)
        else:
            p_in = cal.add("argument", keys * QUERIES * WORD, "p_read", gate, matrix)
            val = cal.add("value", size, "v_read", original, p_in)
            cal.exclusive_accesses[val] = ("argument",)
            end = issue("pv", QUERIES * ISSUE * ceil_div(keys, 64), val)
        if sibling:
            final_v.append((original, size))
        else:
            if skip:
                raise AssertionError("unaccounted skipped panel")
            local_v.append((original, val, size))
            final_v.append(end)

    delivered = cal.add("vector", ACCUMULATORS, "row_ready", matrix, *gates,
                        *(entry[0] if sibling else entry for entry in final_v))
    if sibling:
        prior = delivered
        for original, size in final_v:
            prior = cal.add("value", size, "sibling_exact_read", original, prior)
            local_v.append((original, prior, size))

    result = cal.simulate(policy)
    trace = cal.times
    summary = dict(finish=result["finish"], row=trace[delivered][1],
                   v=peak(trace, local_v) + (ceil_div(len(counts), 8) if observe else 0),
                   kv=peak(trace, local_k + local_v) + ACCUMULATORS
                   + (ceil_div(len(counts), 8) if observe else 0),
                   backing_peak=peak(trace, global_v), backing_bytes=cal.bytes["v_park"] + cal.bytes["v_restore"],
                   argument_bytes=cal.bytes["projection_input"], matrix=result["service_by_resource"]["matrix"],
                   first_flag=trace[gates[0]][1], last_flag=trace[gates[-1]][1],
                   projected_v=cal.bytes["value_write"] // (VALUE_WIDTH * WORD),
                   early_v_done=max((trace[v][1] for _, v, _ in produced if v is not None), default=0),
                   mode=modes, policy=policy, interleave=interleave, sibling=sibling)
    if audit:
        return summary, [(task[:3], s, e) for task, (s, e) in zip(cal.tasks, trace, strict=True)], [
            trace[g][1] for g in gates]
    return summary


def score(row):
    return row["finish"], row["row"], row["kv"], row["backing_peak"], row["backing_bytes"]


def fixed_family(counts, width):
    n = len(counts)
    menus = set(product(("local", "late"), repeat=n)) | set(product(("local", "backed"), repeat=n))
    rows = (replay(counts, width, mode, (), policy, interleave=interleave)
            for mode in sorted(menus) for policy in PRIORITIES for interleave in (False, True))
    frontier = []
    for row in rows:
        metric = score(row)
        if any(all(a <= b for a, b in zip(score(other), metric, strict=True)) for other in frontier):
            continue
        frontier = [other for other in frontier if not all(
            a <= b for a, b in zip(metric, score(other), strict=True))]
        frontier.append(row)
    return sorted(frontier, key=score)


def evaluate(case, counts, width, static):
    zero = sorted(set(range(len(counts))) - set(case["dense_used"]))
    variants = []
    for mode in ("local", "late"):
        for sibling in (False, True):
            allocation = (mode,) * len(counts)
            # Freeze projection order and FIFO before seeing the flags.
            actual, trace, gates = replay(counts, width, allocation, zero, "fifo",
                                          observe=True, sibling=sibling, audit=True)
            fixed = replay(counts, width, allocation, (), "fifo", sibling=sibling)
            for panel in zero:
                _, other, gate = replay(counts, width, allocation, set(zero) - {panel}, "fifo",
                                        observe=True, sibling=sibling, audit=True)
                cutoff = gates[panel]
                assert gate[panel] == cutoff
                actual_prefix = [(task, s, min(e, cutoff)) for task, s, e in trace if s < cutoff]
                other_prefix = [(task, s, min(e, cutoff)) for task, s, e in other if s < cutoff]
                assert actual_prefix == other_prefix
            matched = [row for row in static if row["finish"] <= actual["finish"]
                       and row["row"] <= actual["row"] and row["backing_peak"] <= actual["backing_peak"]]
            best = min(matched, key=lambda row: (row["kv"], score(row)), default=None)
            variants.append(dict(choice=mode, sibling=sibling, adaptive=actual, paired=fixed,
                                 static_limit=best if not sibling else None))
    return dict(head=case["head"], zero=zero, variants=variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    geometry = GEOMETRY.read_bytes()
    source = SUPPORT.read_bytes()
    profile = json.loads(geometry)
    qkv = next(record for records in profile.values() if isinstance(records, list)
               for record in records if isinstance(record, dict) and record.get("name") == "blocks.0.attn.qkv")
    width = qkv["K"]
    assert width == 384 and qkv["N"] == 3 * width
    cases = [row for row in json.loads(source)["records"] if row["head"][0] == 512
             and (row["head"][1] == 0 or row["head"][1:] == [5, 0])]
    counts = tuple(size // (VALUE_WIDTH * WORD) for size in cases[0]["bytes"])
    assert all(row["bytes"] == cases[0]["bytes"] for row in cases)
    static = fixed_family(counts, width)
    args.output.write_text(json.dumps(dict(
        geometry_sha256=sha256(geometry).hexdigest(), source_sha256=sha256(source).hexdigest(),
        persistent_x=sum(counts) * width * WORD, weight_bytes=3 * width * VALUE_WIDTH * WORD,
        provisional_argument=max(counts) * width * WORD,
        provisional_projection_result=max(counts) * 2 * VALUE_WIDTH * WORD, static=static,
        cases=[evaluate(case, counts, width, static) for case in cases],
    ), separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
