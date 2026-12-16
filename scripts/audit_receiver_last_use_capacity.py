"""Verify fan-out cuts with full order enumeration and explicit allocation events."""

import argparse
from collections import defaultdict
from functools import cache
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import zipfile

from receiver_last_use_capacity import Allocation, minimum_peak


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/receiver-last-use-capacity-20261216/protocol.json"


def frozen_rows(spec):
    path = ROOT / spec["admission_protocol"]
    assert sha256(path.read_bytes()).hexdigest() == spec["admission_protocol_sha256"]
    parent = json.loads(path.read_bytes())
    payload = (ROOT / parent["numerical_evidence"]).read_bytes()
    assert sha256(payload).hexdigest() == parent["numerical_evidence_sha256"]
    by_origin = defaultdict(list)
    with zipfile.ZipFile(ROOT / parent["numerical_evidence"]) as box:
        for record in box.read("cases.jsonl").splitlines():
            row = json.loads(record)
            origin = (*row["labels"][:3], row["fixture"])
            by_origin[origin].append(row)
    for group in by_origin.values():
        for offset in range(0, len(group), spec["cohort_size"]):
            yield group[offset:offset + spec["rows_per_case"]]


def possible_orders(rows, profile):
    for positions in combinations(range(rows * 2), rows):
        a_pos = dict(enumerate(positions))
        b_order = list(reversed(range(rows))) if profile == "reverse" else list(range(rows))
        b_pos = dict(zip(b_order, sorted(set(range(rows * 2)) - set(positions)), strict=True))
        lead = 2 if profile == "lag_two" else 0
        if any(b_pos[row] < a_pos[min(rows - 1, row + lead)] for row in range(rows)):
            continue
        order = sorted(range(2 * rows), key=lambda node: a_pos[node] if node < rows else b_pos[node - rows])
        yield order


def resident_peak(order, sizes, initial, allocation, shared):
    rows = len(sizes)
    a_at = [order.index(row) for row in range(rows)]
    b_at = [order.index(rows + row) for row in range(rows)]
    peak = sum(map(sum, initial))
    for moment, _ in enumerate(order):
        live = 0
        for row, row_sizes in enumerate(sizes):
            for panel, size in enumerate(row_sizes):
                last = b_at[row] if allocation == "whole_row" or panel < shared else a_at[row]
                if moment <= last:
                    live += size if moment >= a_at[row] else initial[row][panel]
        peak = max(peak, live)
    return peak


def compare_case(case, raw_rows, spec):
    profile, preloaded, mode, allocation = case["config"]
    rows = len(raw_rows)
    initial = [[size if i < spec["preload_rows"] and j < preloaded else 0
                for j, size in enumerate(row)] for i, row in enumerate(raw_rows)]
    sizes = raw_rows if mode == "archived" else [[x if x else 256 for x in row] for row in initial]
    candidates = list(possible_orders(rows, profile))
    assert case["order"] in candidates
    peaks = {tuple(order): resident_peak(order, sizes, initial, allocation, spec["shared_panels"])
             for order in candidates}
    assert case["capacity"] == min(peaks.values()) == peaks[tuple(case["order"])]
    return len(candidates)


def brute_write_actions(predecessors, allocations):
    """Enumerate all legal byte writes, consumer completions and last-use frees."""
    end = (1 << len(predecessors)) - 1
    filled = tuple(a.stored + a.remaining for a in allocations)

    @cache
    def search(consumed, resident):
        if consumed == end:
            return 0
        options = []
        for i, amount in enumerate(resident):
            if allocations[i].readers & ~consumed and amount < filled[i]:
                options.append(search(consumed, resident[:i] + (amount + 1,) + resident[i + 1:]))
        for node, deps in enumerate(predecessors):
            bit = 1 << node
            if (consumed & bit or deps & ~consumed or
                    any(a.readers & bit and size != full
                        for a, size, full in zip(allocations, resident, filled, strict=True))):
                continue
            consumed_next = consumed | bit
            kept = tuple(size if a.readers & ~consumed_next else 0
                         for a, size in zip(allocations, resident, strict=True))
            options.append(search(consumed_next, kept))
        assert options
        return max(sum(resident), min(options))

    return search(0, tuple(a.stored for a in allocations))


def generic_controls():
    count = 0
    for predecessors, shape in product([(0, 0, 0), (0, 0, 2), (0, 1, 2), (0, 1, 1)],
                                       [(5, 2, 3), (3, 5, 6), (1, 2, 4)]):
        for sizes in product(range(2), repeat=6):
            allocations = [Allocation(sizes[2 * i], sizes[2 * i + 1], mask)
                           for i, mask in enumerate(shape)]
            assert minimum_peak(predecessors, allocations)[0] == brute_write_actions(predecessors, allocations)
            count += 1
    assert minimum_peak((0, 0, 2), [Allocation(0, 5, 5), Allocation(0, 8, 2)]) == (8, (1, 0, 2))
    return count + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    stats = defaultdict(lambda: [0, 0, 0, 0])
    settings = checks = 0
    witness = {"saved": -1}
    for group, cohort in zip(frozen_rows(spec), report["cohorts"], strict=True):
        assert cohort["keys"] == [row["labels"] for row in group] and cohort["fixture"] == group[0]["fixture"]
        raw_rows = [[(65, 129, 256)[code] for code in row["policies"]["32"]["prefix"]["choices"]]
                    for row in group]
        paired = {}
        for case in cohort["cases"]:
            checks += compare_case(case, raw_rows, spec)
            settings += 1
            key, policy = tuple(case["config"][:3]), case["config"][3]
            assert policy not in paired.setdefault(key, {})
            paired[key][policy] = case
        assert set(paired) == set(product(spec["branch_orders"], spec["preload_options"], spec["width_modes"]))
        for key, policies in paired.items():
            whole = policies["whole_row"]["capacity"]
            split = policies["split_at_last_use"]["capacity"]
            assert split <= whole
            record = stats["/".join(map(str, key))]
            record[0] += 1
            record[1] += split < whole
            record[2] += whole
            record[3] += split
            if whole - split > witness["saved"]:
                witness = dict(config=key, saved=whole-split, whole=whole, split=split,
                               keys=cohort["keys"], fixture=cohort["fixture"], rows=raw_rows)
    controls = generic_controls()
    result = dict(settings=settings, full_order_checks=checks, exhaustive_controls=controls,
                  cohorts=len(report["cohorts"]), totals=dict(stats), witnesses=witness)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
