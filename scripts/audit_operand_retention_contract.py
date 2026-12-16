"""Independently verify selective rereads and finite attention panel lifetimes."""

import argparse
from collections import Counter
import gzip
from itertools import combinations, product, zip_longest
import json
from pathlib import Path
from zipfile import ZipFile

from audit_conv_circular_feeder import deadlines, occupancy_peak, reversed_edf, writes_by_address


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/operand-retention-contract-20261216/protocol.json"
CONV_RULES = ROOT / "data/conv-circular-feeder-20261216/protocol.json"
REPORTS = ROOT / "reports/statistics"


def evidence(name):
    with ZipFile(REPORTS / f"2026-12-16-{name}" / "evidence.zip") as archive:
        return json.loads(gzip.decompress(archive.read("summary.json.gz")))


def conv_choices(uses, windows, launch, threshold):
    jobs, epochs = {}, {}
    for word, offsets in uses.items():
        window = windows[word]
        ends = [i for i in range(1, len(offsets))
                if threshold is not None and offsets[i] - offsets[i - 1] >= threshold
                and launch + offsets[i - 1] < window[2]]
        start = 0
        for stop in [*ends, len(offsets)]:
            job = (word, start)
            jobs[job] = offsets[start:stop]
            release = window[1] if start == 0 else max(window[1], launch + offsets[start - 1])
            epochs[job] = (window[0], release, window[2])
            start = stop
    return jobs, epochs


def peak_of(intervals):
    events = Counter()
    for start, end in intervals:
        if start < end:
            events[start] += 1
            events[end] -= 1
    return occupancy_peak(events)


def audit_conv(cases, protocol, counts, samples):
    rules = json.loads(CONV_RULES.read_bytes())
    original = {tuple(case["setting"]): case for case in evidence("conv-circular-feeder")["entries"]}
    expected = product(protocol["channel_words"], protocol["depths"],
                       ("im2col", "winograd"), protocol["issue_gaps"])
    for (channels, depth, mode, gap), case in zip(expected, cases, strict=True):
        setting = [protocol["row_pitch"], channels, depth, protocol["layout"], protocol["write_gap"], protocol["port"]]
        assert case["setting"] == setting and case["mode"] == mode and case["gap"] == gap
        uses, issues = deadlines(rules["output_columns"], channels, rules["words_per_packet"], mode, gap)
        windows, cal = writes_by_address(uses, rules, setting)
        assert case["words"] == len(uses)
        prior = original[tuple(setting)]["modes"][mode]["gaps"][str(gap)][0]
        launch, _, single_peak, forced = prior
        assert case["first"] == prior
        assert reversed_edf(windows, cal, uses, launch - 1) is None
        assert forced == peak_of((windows[word][2], launch + ts[-1]) for word, ts in uses.items())
        overlap = peak_of((ts[0], ts[-1]) for ts in uses.values())
        assert case["cross_peak"] == overlap
        counts["conv/earliest_launches"] += 1
        counts["conv/forced_peak_matches_single"] += forced == single_peak
        for (offset, threshold), trial in zip(product(protocol["launch_offsets"], [None, *protocol["split_gaps"]]),
                                             case["trials"], strict=True):
            at = launch + offset
            jobs, local = conv_choices(uses, windows, at, threshold)
            reads = reversed_edf(local, cal, jobs, at)
            peak = None if reads is None else peak_of((t + 1, at + jobs[j][-1]) for j, t in reads.items())
            assert trial == [offset, threshold, len(jobs), peak]
            counts["conv/trials"] += 1
            if peak is None:
                counts["conv/port_rejections"] += 1
                continue
            assert forced <= peak
            assert len(jobs) >= len(uses) + max(overlap - peak, 0)
            if offset == 0 and peak < single_peak:
                counts["conv/unchanged_launch_reductions"] += 1
                key = f"conv/{mode}/{depth}/{gap}/{channels}"
                previous = samples.get(key)
                if previous is None or (peak, len(jobs)) < tuple(previous["peak_reads"]):
                    samples[key] = dict(setting=setting, finish=prior[1], words=len(uses), forced=forced,
                                        baseline_peak=single_peak, peak_reads=[peak, len(jobs)],
                                        overlap=overlap, threshold=threshold)


def max_cache(choices, cap):
    return combinations(sorted(choices), min(len(choices), cap))


def fixed_misses(requests, cap):
    states = {frozenset(): 0}
    for panel in requests:
        following = {}
        for kept, misses in states.items():
            value = misses + (panel not in kept)
            for subset in max_cache(kept | {panel}, cap):
                taken = frozenset(subset)
                following[taken] = min(following.get(taken, value), value)
        states = following
    return min(states.values())


def active(offsets, lengths):
    return sum(pos not in (0, end) for pos, end in zip(offsets, lengths, strict=True))


def order_dp(paths, cap, row_cap, cutoff):
    lengths = tuple(map(len, paths))
    layers = {(tuple(0 for _ in paths), frozenset()): 0}
    for _ in range(sum(lengths)):
        later = {}
        for (offsets, kept), cost in layers.items():
            for row, at in enumerate(offsets):
                if at == lengths[row]:
                    continue
                new = list(offsets)
                new[row] += 1
                if active(new, lengths) > row_cap:
                    continue
                panel = paths[row][at]
                cost_after = cost + (panel not in kept)
                if cost_after >= cutoff:
                    continue
                future = set().union(*(set(row_path[at:]) for row_path, at in zip(paths, new, strict=True)))
                available = (kept | {panel}) & future
                if cost_after + len(future - available) >= cutoff:
                    continue
                for selected in max_cache(available, cap):
                    state = tuple(new), frozenset(selected)
                    later[state] = min(later.get(state, cost_after), cost_after)
        layers = later
        if not layers:
            break
    return min(layers.values(), default=cutoff)


def verify_witness(paths, item):
    cap, row_cap = item["panel_budget"], item["row_budget"]
    lengths = tuple(map(len, paths))
    progress = [0] * len(paths)
    resident = set()
    loads = 0
    for row, next_mask in item["trace"]:
        assert 0 <= row < len(paths) and progress[row] < lengths[row]
        panel = paths[row][progress[row]]
        loads += panel not in resident
        updated = {i for i in range(next_mask.bit_length()) if next_mask >> i & 1}
        assert updated <= resident | {panel} and len(updated) <= cap
        resident = updated
        progress[row] += 1
        assert active(progress, lengths) <= row_cap
    assert tuple(progress) == lengths and item["optimum"] == loads


def input_attention(case, k, menu):
    if menu == "bf16":
        expected = [[start, min(case["keys"], start + 128), "bf16"] for start in range(0, case["keys"], 128)]
        return [expected for _ in case["source_scales"]]
    record, = (plan for plan in case["plans"]
               if (plan["menu"], plan["denominator"], plan["evidence"]) == ("direct", k, "signed"))
    return record[menu]["paths"]


def audit_attention(rows, protocol, counts, samples):
    depths = protocol["denominators"]
    expected = ((case, k, menu) for case in evidence("attention-packet-selection")["cases"]
                for k, menu in product(depths, ("bf16", "individual", "shared"))
                if k == depths[0] or menu != "bf16")
    totals = Counter()
    for (case, k, menu), record in zip(expected, rows, strict=True):
        assert record["head"] == case["head"] and record["k"] == k and record["menu"] == menu
        paths, catalog = record["paths"], record["catalog"]
        source = input_attention(case, k, menu)
        replay = [[[begin, end, mode == "bf16"] for begin, end, mode in path] for path in source]
        assert replay == [[catalog[i] for i in path] for path in paths]
        assert len({tuple(panel) for panel in catalog}) == len(catalog)
        assert record["issues"] == sum(map(len, paths))
        for (budget, active_rows), item in zip(product(protocol["panel_budgets"], protocol["active_row_budgets"]),
                                               record["records"], strict=True):
            assert (item["panel_budget"], item["row_budget"]) == (budget, active_rows)
            verify_witness(paths, item)
            order = []
            for start in range(0, len(paths), active_rows):
                interleaved = zip_longest(*paths[start:start + active_rows])
                order.extend(i for group in interleaved for i in group if i is not None)
            assert fixed_misses(order, budget) == item["baseline"]
            if budget:
                assert len(catalog) <= item["optimum"]
                if item["optimum"] > len(catalog):
                    assert order_dp(paths, budget, active_rows, item["optimum"]) == item["optimum"]
                    counts["attention/exact_order_checks"] += 1
            else:
                assert item["optimum"] == record["issues"]
            counts["attention/trace_checks"] += 1
            key = f"{k}/{menu}/{budget}/{active_rows}"
            totals[key + "/optimal_loads"] += item["optimum"]
            totals[key + "/round_robin_loads"] += item["baseline"]
            totals[key + "/catalog_panels"] += len(catalog)
            totals[key + "/issues"] += record["issues"]
            if item["optimum"] < item["baseline"]:
                counts["attention/strict_order_improvements"] += 1
                samples.setdefault(f"attention/{menu}/{budget}/{active_rows}",
                                   dict(head=record["head"], paths=paths, catalog=catalog, item=item))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    config = json.loads(PROTOCOL.read_bytes())
    data = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    counts, samples = Counter(), {}
    audit_conv(data["convolution"], config["convolution"], counts, samples)
    totals = audit_attention(data["attention"], config["attention"], counts, samples)
    result = dict(counts=counts, totals=totals, samples=samples)
    (target / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
