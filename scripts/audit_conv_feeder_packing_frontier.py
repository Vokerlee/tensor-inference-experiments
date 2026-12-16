"""Rebuild each feasible frontier using job-ordered source matching."""

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_bank_deadlines import ROOT, construct, max_in_suffix


PROTOCOL = ROOT / "data/conv-feeder-packing-frontier-20261216/protocol.json"
FIELDS = ("size", "channels", "layout", "port", "width")
AXES = ("input_sizes", "channels", "layouts", "ports", "reduction_widths")


def match_by_release(jobs, forbidden, start):
    if not jobs:
        return []
    end = start + max(first for _, first, _ in jobs)
    open_slots = [slot for slot in range(end) if slot not in forbidden]
    intervals = []
    for release, first, last in jobs:
        position = bisect_right(open_slots, start + first - 1) - 1
        if position < 0 or open_slots[position] < release:
            return None
        read = open_slots.pop(position)
        intervals.append((read + 1, start + last))
    return intervals


def replay(row, protocol, issues):
    use, bank, released, writes, count, _ = construct(row, protocol)
    assert issues == count
    occupied = writes if row["port"] == "1p" else [set() for _ in writes]
    jobs = [[] for _ in occupied]
    for word, offsets in use.items():
        jobs[bank[word]].append((released[word], offsets[0], offsets[-1]))
    for queue in jobs:
        queue.sort(reverse=True)
    limit = max(released.values()) + max(len(queue) for queue in jobs)
    points = []
    peak_bound = len(use) + 1
    for start in range(limit + 1):
        intervals = []
        for queue, blocked in zip(jobs, occupied, strict=True):
            assigned = match_by_release(queue, blocked, start)
            if assigned is None:
                break
            intervals.extend(assigned)
        else:
            events = Counter()
            for delivered, retired in intervals:
                assert delivered <= retired
                events[delivered] += 1
                events[retired] -= 1
            live = peak = 0
            for stamp in sorted(events):
                live += events[stamp]
                peak = max(peak, live)
            assert live == 0
            if peak < peak_bound:
                peak_bound = peak
                points.append([start, start + (count - 1) * row["gap"], peak])

    # Check suffix ranks by a third matching direction at representative cuts.
    probes = 0
    for start, finish, peak in points:
        all_uses = sorted(start + offsets[-1] for offsets in use.values())
        for cut in {start, (start + finish) // 2, finish}:
            future_reads = sum(max_in_suffix([(release, start + first - 1) for release, first, _ in queue],
                                            blocked, cut)
                               for queue, blocked in zip(jobs, occupied, strict=True))
            assert len(use) - future_reads - bisect_right(all_uses, cut) <= peak
            probes += 1
    return points, limit + 1, probes


def audit_case(case, protocol, totals):
    budgets = [None, *protocol["cache_budgets_words"]]
    count = (case["size"] - 2) ** 2
    channel, width = case["channels"], case["width"]
    finish = {}
    assert set(case["modes"]) == set(protocol["modes"])
    for mode, groups in protocol["modes"].items():
        entry = case["modes"][mode]
        direct = bool(groups)
        panels = sum(-(-(group * channel) // width) for group in groups) if direct else 4 * -(-channel // width)
        assert entry["issues"] == count * panels
        assert set(entry["frontiers"]) == {str(gap) for gap in protocol["issue_gaps"]}
        envelope = {budget: [] for budget in budgets}
        for gap in protocol["issue_gaps"]:
            row = case | {"lowering": "im2col" if direct else "winograd", "tap_groups": groups, "gap": gap}
            frontier, launches, probes = replay(row, protocol, entry["issues"])
            assert entry["frontiers"][str(gap)] == frontier
            totals["launches"] += launches
            totals["audited_frontiers"] += 1
            totals["suffix_probes"] += probes
            for _, last_issue, peak in frontier:
                for budget in budgets:
                    if budget is None or peak <= budget:
                        envelope[budget].append(last_issue)
        finish[mode] = {budget: min(eligible) if eligible else None for budget, eligible in envelope.items()}

    compared = {}
    for mode, envelope in finish.items():
        if mode == "winograd":
            continue
        for budget, direct in envelope.items():
            wino = finish["winograd"][budget]
            label = f"{mode}/{budget}"
            compared[label] = [direct, wino]
            if direct is None and wino is None:
                winner = "neither"
            elif direct == wino:
                winner = "tie"
            else:
                a = float("inf") if direct is None else direct
                b = float("inf") if wino is None else wino
                winner = "im2col" if a < b else "winograd"
                issue_delta = case["modes"][mode]["issues"] - case["modes"]["winograd"]["issues"]
                if (a < b and issue_delta > 0) or (a > b and issue_delta < 0):
                    totals[f"{label}/opposes_issues"] += 1
            totals[f"{label}/{winner}"] += 1
    assert case["compared"] == compared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    report = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    totals = Counter()
    cases = report["cases"]
    settings = list(product(*(protocol[axis] for axis in AXES)))
    assert [tuple(case[key] for key in FIELDS) for case in cases] == settings
    for case in cases:
        audit_case(case, protocol, totals)
    summary = {"counts": {"paired_settings": len(cases)}, "totals": totals}
    checked = {key: value for key, value in totals.items() if key not in {"audited_frontiers", "suffix_probes"}}
    assert checked == report["totals"]
    (target / "audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
