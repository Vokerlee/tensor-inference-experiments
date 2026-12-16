"""Compare hardware convolution source service under bounded retention."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_bank_deadlines import ROOT, bank_of, bounds, cache_peak, input_stream, latest, requests


PROTOCOL = ROOT / "data/conv-feeder-packing-frontier-20261216/protocol.json"
FIELDS = ("size", "channels", "layout", "port", "width")
AXES = ("input_sizes", "channels", "layouts", "ports", "reduction_widths")


def profile(operands, gap, releases, occupied, layout, port):
    first, last = bounds(operands, gap)
    assert first.keys() == releases.keys()
    jobs = [[] for _ in occupied]
    for word, offset in first.items():
        bank = bank_of(word, len(jobs), layout)
        jobs[bank].append((offset, releases[word], word))

    # At this launch every bank can fit all its reads after its last write.
    # Latest schedules at larger launches only translate that schedule.
    limit = max(releases.values()) + max(map(len, jobs))
    frontier = []
    best_peak = len(releases) + 1
    for start in range(limit + 1):
        reads = latest(jobs, occupied, start, port == "1p")
        if reads is None:
            continue
        peak = cache_peak(reads, last, start)
        if peak < best_peak:
            frontier.append([start, start + gap * (len(operands) - 1), peak])
            best_peak = peak
    assert frontier
    return frontier, limit + 1


def compare_modes(modes, budgets):
    outcomes = Counter()
    witness = {}
    winograd = modes["winograd"]

    def finish(mode, budget):
        choices = [end for frontier in mode["frontiers"].values()
                   for _, end, peak in frontier if budget is None or peak <= budget]
        return min(choices, default=None)

    for name, mode in modes.items():
        if name == "winograd":
            continue
        issue_delta = mode["issues"] - winograd["issues"]
        for budget in [None, *budgets]:
            direct, transformed = finish(mode, budget), finish(winograd, budget)
            if direct is None and transformed is None:
                result = "neither"
            elif transformed is None or (direct is not None and direct < transformed):
                result = "im2col"
            elif direct is None or transformed < direct:
                result = "winograd"
            else:
                result = "tie"
            outcomes[f"{name}/{budget}/{result}"] += 1
            if (result == "im2col" and issue_delta > 0) or (result == "winograd" and issue_delta < 0):
                outcomes[f"{name}/{budget}/opposes_issues"] += 1
            witness[f"{name}/{budget}"] = [direct, transformed]
    return outcomes, witness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    cases, totals = [], Counter()
    for settings in product(*(protocol[axis] for axis in AXES)):
        size, channels, layout, port, width = settings
        values = protocol["values_per_word"]
        chunks, capacity = channels // values, width // values
        releases, occupied = input_stream(size, chunks, protocol["bank_bundles"], layout)
        modes = {}
        for name, groups in protocol["modes"].items():
            lowering = "im2col" if groups else "winograd"
            operands = list(requests(size, chunks, capacity, lowering, groups))
            frontiers = {}
            for gap in protocol["issue_gaps"]:
                values_at_gap, launches = profile(operands, gap, releases, occupied, layout, port)
                frontiers[str(gap)] = values_at_gap
                totals["launches"] += launches
            modes[name] = {"issues": len(operands), "frontiers": frontiers}
        outcomes, compared = compare_modes(modes, protocol["cache_budgets_words"])
        totals.update(outcomes)
        cases.append(dict(zip(FIELDS, settings, strict=True)) | {"modes": modes, "compared": compared})

    target.mkdir(parents=True, exist_ok=False)
    report = {"protocol_sha256": sha256(raw).hexdigest(), "cases": cases, "totals": totals}
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(f"Computed {len(cases)} paired settings and {totals['launches']} launch candidates", flush=True)


if __name__ == "__main__":
    main()
