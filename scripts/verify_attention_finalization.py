"""Audit square-test finalization, service, and rollover for the P/V gate."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from attention_common_path_guard import ceil_div, ceil_root
from compare_attention_joint_decision import arrival
from compare_attention_protected_path import ROOT, archive
from verify_attention_scale_envelope import envelope, load_head


PARENT = ROOT / "reports/statistics/2026-12-20-attention-scale-envelope/result.json"
LANES = 64
DEADLINE = 36


def row_packets(case, row, index, recipe, p, metadata, ep, head_max):
    word = 1 << max(0, -ep - 24)
    square = 1 << max(0, -2 * ep - 44)
    amount = max(1, ceil_div(head_max * word, 16))
    minimum_normal = 1 << max(0, -126 - ep)
    probability_mass = sum(((x * 255) // 256) // word for x in p[index] if x >= minimum_normal)
    budget = probability_mass * word * head_max // 128
    output = []
    for span in case["paths"][recipe][0]:
        lo, hi, kind = span
        if kind != "direct":
            continue
        constants = metadata[2][tuple(span)]
        stats = envelope(p[index][lo:hi], 1 << max(0, -ep), (word, square))
        low, high, moment = stats["rounded"]
        length = hi - lo
        min_abs = 0 if low <= 0 <= high else min(abs(low), abs(high))
        max_abs = max(abs(low), abs(high))
        radicand = (length * moment * square - (min_abs * word)**2) * constants.spread
        mean = max_abs * word * constants.mean
        exact = ceil_div(ceil_div(ceil_root(radicand), length) + mean, amount)
        overflow = stats["peak_rounded"] >= 1 << 23 or moment >= 1 << 24
        # A downward budget grid is chosen from the representation
        # limit, before the row arrives. Use an upward static weight
        # for the tail Q term, with no min-absolute-mean subtraction.
        budget_cap = ((1 << 24) - 1) * word * head_max // 128
        shift = max(0, (budget_cap * length).bit_length() - 24)
        coefficient = ceil_div(length * square * constants.spread, 1 << (2 * shift))
        normalized_root_input = ceil_div(radicand, (length * amount)**2)
        normalized_mean = ceil_div(mean, amount)
        normalized_early = ceil_root(normalized_root_input) + normalized_mean
        assert normalized_early >= exact
        output.append(dict(row=row, start=lo, stop=hi, mean=mean, radicand=radicand, length=length,
                           exact=exact, dispersion=constants.spread, overflow=overflow,
                           compare_shift=shift, upward_weight=coefficient, variance_counter=moment,
                           normalized_root_input=normalized_root_input, normalized_mean=normalized_mean,
                           normalized_early=normalized_early,
                           close=arrival(hi - 1, row) + 1))
    base_overflow = probability_mass >= 1 << 24 or any(x["overflow"] for x in output)
    return dict(packets=output, budget=budget, amount=amount, base_overflow=base_overflow,
                overflow=base_overflow or sum(x["exact"] for x in output) >= 1 << 24)


def ceiling_unit(budget, amount):
    return budget // amount


def finish_row(row):
    packets = row["packets"]
    budget, amount = row["budget"], row["amount"]
    early = sum(packet["exact"] for packet in packets[:-1])
    tail = packets[-1]
    # The original certificate rounds the entire bound of each packet
    # to an upper grid. Subtract the early packet counts from the
    # floored budget and restore the tail's exact physical margin.
    remaining = (ceiling_unit(budget, amount) - early) * amount - tail["mean"]
    previous = not row["overflow"] and sum(p["exact"] for p in packets) * amount <= budget
    # The final comparison enforces the full grid budget without
    # constructing a final root counter. Earlier counters still
    # refuse on overflow.
    if not row["base_overflow"]:
        assert ceiling_unit(budget, amount) < 1 << 24
    squared = (max(0, remaining) * tail["length"])**2
    replaced = (not row["base_overflow"] and early < 1 << 24
                and remaining >= 0 and tail["radicand"] <= squared)
    assert previous == replaced
    normalized_early = sum(p["normalized_early"] for p in packets[:-1])
    normalized_margin = (ceiling_unit(budget, amount) - normalized_early) * amount - tail["mean"]
    left = tail["variance_counter"] * tail["upward_weight"]
    right_input = (max(0, normalized_margin) * tail["length"]) >> tail["compare_shift"]
    right = right_input**2
    assert right_input < 1 << 24
    compact = (not row["base_overflow"] and normalized_early < 1 << 24 and normalized_margin >= 0 and left <= right)
    assert not compact or replaced
    # Reserve the all-ones root word as an early refusal token.
    # This leaves 56 bits for each in-flight early packet and
    # does not require an additional bit in the root queue.
    early_overflows = [i for i, packet in enumerate(packets[:-1])
                       if packet["normalized_root_input"] >= (1 << 40) - 1
                       or packet["normalized_mean"] >= 1 << 16]
    return dict(original=previous, square_tail=replaced, normalized_square=compact,
                fixed_payload_accepts=compact and not early_overflows,
                early_payload_overflows=early_overflows,
                normalized_width=dict(weight=tail["upward_weight"].bit_length(),
                                      variance=tail["variance_counter"].bit_length(),
                                      left=left.bit_length(), right=right.bit_length(), right_input=right_input.bit_length()),
                tail_budget=remaining,
                width=dict(radicand=tail["radicand"].bit_length(),
                           squared_budget=squared.bit_length(),
                           sum_early=early.bit_length()))


def weighted(packets, mode):
    """Bound the sum of unfloored radii from V-only packet weights."""
    terms = [Fraction(packet["radicand"], packet["length"]**2) for packet in packets]
    if mode == "uniform":
        weights = [1] * len(packets)
    else:
        # The spread is compiled from V, independently of P.
        weights = [max(1, ceil_div(ceil_root(packet["dispersion"]), packet["length"]))
                   for packet in packets]
    return sum(weights) * sum(radius / weight for radius, weight in zip(terms, weights, strict=True))


def grouped(row, count, mode):
    packets = row["packets"]
    early = sum(p["exact"] for p in packets[:-count]) * row["amount"]
    parts = packets[-count:]
    margin = row["budget"] - early - sum(p["mean"] for p in parts)
    square = weighted(parts, mode)
    accepts = not row["overflow"] and margin >= 0 and square <= margin**2
    individual = sum(ceil_div(ceil_root(p["radicand"]), p["length"]) for p in parts)
    grouped_upper = ceil_root(ceil_div(square.numerator, square.denominator))
    return dict(accepts=accepts, count=count, mode=mode, margin=margin,
                individual_radius=individual, grouped_radius=grouped_upper)


def schedule(rows, *, finish, slots, prep, accumulate, normalized=False, bypass=False):
    """List schedule separate prepare, root and compare work with named limits."""
    jobs = []
    groups = []
    for row, data in enumerate(rows):
        last_early = None
        for i, packet in enumerate(data["packets"]):
            base = f"{row}/{i}"
            stage = f"{base}/prep"
            jobs.append((stage, "prepare", packet["close"], prep, ()))
            tail = i + 1 == len(data["packets"])
            if tail and finish == "square":
                final = f"{base}/compare"
                deps = (stage,) if last_early is None else (stage, last_early)
                jobs.append((final, "compare", 0, 1, deps))
            else:
                root = f"{base}/root"
                jobs.append((root, "root", 0, 2, (stage,)))
                update = f"{base}/accumulate"
                deps = (root,) if last_early is None else (root, last_early)
                jobs.append((update, "accumulate", 0, accumulate, deps))
                last_early = update
                if tail:
                    final = f"{base}/compare"
                    jobs.append((final, "compare", 0, 1, (update,)))
            groups.append((packet, stage, final if tail else last_early))
    resources = {name: [0] * slots for name in ("prepare", "root", "accumulate", "compare")}
    completed = {}
    starts = {}
    pending = jobs.copy()
    while pending:
        available = []
        for i, (name, resource, release, ticks, deps) in enumerate(pending):
            if all(pred in completed for pred in deps):
                lane = min(range(slots), key=resources[resource].__getitem__)
                start = max(release, resources[resource][lane], *(completed[p] for p in deps))
                available.append((start, i, lane, name, resource, ticks))
        assert available
        start, i, lane, name, resource, ticks = min(available)
        starts[name] = start
        completed[name] = resources[resource][lane] = start + ticks
        pending.pop(i)
    roll = []
    resident = []
    for packet, stage, done in groups:
        if packet["stop"] != rows[packet["row"]]["packets"][-1]["stop"]:
            # When the next packet is taking input, unfinished prep
            # requires a snapshot of the three 24-bit active words.
            direct_roll = bypass and prep == 1 and starts[stage] == packet["close"]
            if not direct_roll:
                roll.append((packet["close"], completed[stage], 9))
            # The post-prep root data and mean use their true integer
            # widths for this sample. That transient is not in the 30 B.
            fields = ((packet["normalized_root_input"], packet["normalized_mean"]) if normalized
                      else (packet["radicand"], packet["mean"]))
            width = (sum(x.bit_length() for x in fields) + 7) // 8
            resident.append((completed[stage], completed[done], width))
    def peak(intervals):
        times = sorted({t for a, b, _ in intervals for t in (a, b)})
        return max((sum(size for lo, hi, size in intervals if lo <= t < hi) for t in times), default=0)
    end = max(completed.values())
    fixed_pipeline = [(lo, hi, 7) for lo, hi, _ in resident]
    tail_started = [starts[f"{i}/{len(row['packets']) - 1}/prep"] for i, row in enumerate(rows)]
    tail_state_can_reuse = not any(hi > min(tail_started) for _, hi, _ in resident)
    return dict(finish=finish, lanes_per_resource=slots, prepare_ticks=prep, accumulate_ticks=accumulate,
                normalized=normalized, bypass=bypass,
                done=end, on_time=end <= DEADLINE, rollover_snapshot_bytes=peak(roll),
                occupied_bytes_including_counter_state=30 + peak(roll + resident),
                fixed_payload_peak=30 + peak(roll + fixed_pipeline) if normalized else None,
                tail_state_can_reuse=tail_state_can_reuse,
                starts=starts, completed=completed)


def run():
    data = PARENT.read_bytes()
    archived = json.loads(data)
    recipes = tuple(archived["recipe"])
    cases = archive("attention-common-path-guard")["cases"]
    by_head = {}
    rows = []
    for cid in (18, 21, archived["holdout"]["case"]):
        case = cases[cid]
        head = tuple(case["head"])
        if head not in by_head:
            by_head[head] = load_head(head)
        p, _, raw_v, metadata, ep, _ = by_head[head]
        vmax = max(abs(x) for v in raw_v for x in v)
        ready_rows = [row_packets(case, row, index, recipes[row], p, metadata, ep, vmax)
                      for row, index in enumerate(case["pair"])]
        decisions = [finish_row(row) for row in ready_rows]
        previous = archived["train"].get(str(cid), archived["holdout"])
        assert all(r["square_tail"] == old["compact"]["accepts"] for r, old in zip(decisions, previous["rows"], strict=True))
        assert not all(r["fixed_payload_accepts"] for r in decisions) or previous["compact_accepts"]
        bounds = [[grouped(row, n, mode) for n, mode in product((2, 4), ("uniform", "v_dispersion"))]
                  for row in ready_rows]
        schedules = [schedule(ready_rows, finish=finish, slots=slots, prep=prep, accumulate=1)
                     for finish, slots, prep in product(("root", "square"), (1, 2), (1, 2))]
        schedules.extend(schedule(ready_rows, finish="square", slots=2, prep=prep, accumulate=1,
                                  normalized=True, bypass=bypass)
                         for prep, bypass in product((1, 2), (False, True)))
        rows.append(dict(case=cid, head=head, inputs=ready_rows, decisions=decisions,
                         bounds=bounds, schedules=schedules))
    return dict(parent_sha256=sha256(data).hexdigest(), lanes=LANES, deadline=DEADLINE, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
