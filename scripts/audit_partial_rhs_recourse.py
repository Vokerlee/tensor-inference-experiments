"""Verify mandatory RHS loads, residual matching and idle-link windows."""

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import product
import json
from pathlib import Path

from audit_conv_lend_period_witness import check
from audit_learned_gemm_scan_order import ownership
from partial_rhs_recourse import PROTOCOL, controls, fixtures, program_for


def feasible(left, right, demands, ready):
    return all((1 - ready[u]) + (right[v] - ready[left + v]) <= last for u, v, last in demands)


def verify_middle(left, right, demands, initial, row):
    total = left + len(right)
    capacities = [1] * left + right
    assert len(row["middle"]) == total
    after = [a + b for a, b in zip(initial, row["middle"], strict=True)]
    assert all(lo <= now <= cap for lo, now, cap in zip(initial, after, capacities, strict=True))
    assert feasible(left, right, demands, after)
    hard_left = {u for u, _, last in demands if last == 0 and not initial[u]}
    assert row["forced"] == sorted(hard_left)
    floors = [max([0, *(right[v] - last for _, i, last in demands if i == v)]) for v in range(len(right))]
    assert row["floors"] == floors
    baseline = sum(max(0, floor - original) for floor, original in zip(floors, initial[left:], strict=True))
    fixed = initial[:left] + [max(x, y) for x, y in zip(initial[left:], floors, strict=True)]
    for u in hard_left:
        fixed[u] = 1
    distinct = set()
    for u, index in row["matching"]:
        v = index - left
        assert 0 <= u < left <= index < total
        assert u not in distinct and index not in distinct
        distinct.update((u, index))
        pair = [last for a, b, last in demands if (a, b) == (u, v)]
        assert pair and fixed[index] < right[v] and not fixed[u]
        assert not feasible(left, right, [(u, v, min(pair))], fixed)
    cost = sum(row["middle"])
    assert cost == baseline + len(hard_left) + len(row["matching"])
    unconditional = min(sum(y - x for x, y in zip(initial, ready, strict=True))
                        for ready in product(*(range(x, cap + 1) for x, cap in zip(initial, capacities, strict=True)))
                        if feasible(left, right, demands, ready))
    assert unconditional == cost
    return baseline, cost


def independent_windows(p, setup, masks, timing, calendar, witness):
    event_count = check(p, witness, timing, calendar)
    end = witness["end_tile"]
    count = witness["patterns"] * timing["tiles_per_input_pattern"]
    first = end - count
    start_index = p.tile_boundaries[first]
    span = witness["period"]
    ticks = timing["token_ticks"]
    offsets = witness["starts"]
    row_nodes, _ = ownership(p)
    phase = {offsets[k] % span for k in range(event_count)
             if p.events[start_index + k].kind in ("F", "R")}

    def time(node):
        copies = (node - start_index) // event_count
        return offsets[node - start_index - copies * event_count] + copies * span

    verified = []
    for i in range(first, end):
        number = i % len(masks)
        mask = masks[number]
        obs, = [j for j in row_nodes[i] if p.events[j].kind == "observe"]
        end_observe = time(obs) + p.events[obs].duration
        fs = [j for j in row_nodes[i] if p.events[j].kind == "F"]
        for panel in range(3):
            if mask & (1 << panel):
                position = 2 * panel - (mask & ((1 << panel) - 1)).bit_count()
                before = time(fs[position])
                occupied = sum(slot % span in phase for slot in range(end_observe + (-end_observe % ticks), before, ticks))
                total = before // ticks - (-(-end_observe // ticks))
                assert 0 <= occupied <= total
                verified.append([setup["rows"][number], panel, i - first, before - end_observe, total - occupied])
    return verified


def summarize(spec, identity, validated):
    full = identity["panel_tokens"]
    size = spec["transfer_bytes"]
    sensitivity = full // spec["saved_weight_bytes_per_element"]
    loads = Counter()
    examples = {}
    neighbors = defaultdict(set)
    for row in validated:
        key = row["setup"]
        for calendar, windows in row["schedules"].items():
            for source, panel, _, time, idle in windows:
                neighbors[panel].add(source)
                loads["issue_windows"] += 1
                loads["empty_windows"] += int(idle == 0)
                loads["full_fp32_panel_fits"] += int(idle >= full)
                loads["hypothetical_int8_panel_fits"] += int(idle >= sensitivity)
                loads["max_idle_tokens"] = max(loads["max_idle_tokens"], idle)
                loads["max_guard_to_first_send_ticks"] = max(loads["max_guard_to_first_send_ticks"], time)
                if idle > examples.get("largest_window", {}).get("idle", -1):
                    examples["largest_window"] = dict(setup=key, order=row["order"], calendar=calendar,
                                                      phase_window=time, idle=idle, panel=panel, source=source)
    loads["min_already_present_fp32_bytes"] = (full - loads["max_idle_tokens"]) * size
    loads["min_already_present_hypothetical_int8_bytes"] = (sensitivity - loads["max_idle_tokens"]) * size
    use = [dict(panel=panel, distinct_source_rows=len(rows)) for panel, rows in sorted(neighbors.items())]
    return loads, examples, use


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    spec = json.loads(PROTOCOL.read_bytes())
    stored = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    totals = Counter()
    for case, row in zip(controls(spec), stored["controls"], strict=True):
        baseline, optimum = verify_middle(*case, row)
        totals["weighted_controls"] += 1
        totals["mandatory_rhs_load_controls"] += int(baseline > 0)
        totals["middle_transfer_sum"] += optimum
    prior, live, cases, identity = fixtures(spec)
    assert stored["identity"] == identity
    for case, row in zip(cases, stored["traces"], strict=True):
        setup, masks, order = (case[k] for k in ("setup", "masks", "order"))
        assert (setup, order) == (row["setup"], row["order"])
        p = program_for(setup, masks, prior, order)
        expected = {}
        for calendar, record in case["schedules"].items():
            if record["witness"] is not None:
                expected[calendar] = independent_windows(p, setup, masks, live, calendar, record["witness"])
                totals["repeated_schedules"] += 1
        assert row["schedules"] == expected
        totals["learned_graphs"] += 1
    loads, examples, use = summarize(spec, identity, stored["traces"])
    report = dict(counts=totals, identity=identity, link=loads, reuse=use, examples=examples)
    (target / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
