"""Compute exact worst-case completion capacity at a read-only tensor fan-out."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from ltx_late_vector_admission import PAYLOAD, cohorts, frozen, source_rows

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/receiver-last-use-capacity-20261216/protocol.json"


@dataclass(frozen=True)
class Allocation:
    stored: int
    remaining: int
    readers: int


def minimum_peak(predecessors, allocations):
    """Minimize the largest edge cost on the lattice of consumed downsets."""
    terminal = (1 << len(predecessors)) - 1
    best = {0: (sum(a.stored for a in allocations), ())}
    for completed in range(terminal):
        if completed not in best:
            continue
        peak, order = best[completed]
        live = sum(a.stored + (a.remaining if a.readers & completed else 0)
                   for a in allocations if a.readers & ~completed)
        for node, required in enumerate(predecessors):
            step = 1 << node
            if completed & step or required & ~completed:
                continue
            fill = sum(a.remaining for a in allocations
                       if a.readers & step and not a.readers & completed)
            following = completed | step
            proposal = max(peak, live + fill), order + (node,)
            if following not in best or proposal < best[following]:
                best[following] = proposal
    return best[terminal]


def branch_dependencies(rows, profile):
    predecessors = [0] * (2 * rows)
    b_order = list(range(rows - 1, -1, -1) if profile == "reverse" else range(rows))
    for row in range(1, rows):
        predecessors[row] = 1 << (row - 1)
    for position, row in enumerate(b_order):
        after = min(rows - 1, row + 2) if profile == "lag_two" else row
        predecessors[rows + row] = 1 << after
        if position:
            predecessors[rows + row] |= 1 << (rows + b_order[position - 1])
    return predecessors


def row_allocations(rows, shared, preload_rows, preloaded, mode, allocation):
    result = []
    for row, sizes in enumerate(rows):
        stored = [size if row < preload_rows and panel < preloaded else 0
                  for panel, size in enumerate(sizes)]
        upper = [current or (size if mode == "archived" else PAYLOAD[-1])
                 for size, current in zip(sizes, stored, strict=True)]
        recent = [bound - current for bound, current in zip(upper, stored, strict=True)]
        a_node = 1 << row
        b_node = 1 << (len(rows) + row)
        if allocation == "whole_row":
            result.append(Allocation(sum(stored), sum(recent), a_node | b_node))
        else:
            result.append(Allocation(sum(stored[:shared]), sum(recent[:shared]), a_node | b_node))
            result.append(Allocation(sum(stored[shared:]), sum(recent[shared:]), a_node))
    return result


def compare(group, spec):
    rows = [[PAYLOAD[code] for code in entry["policies"][spec["tolerance"]]["prefix"]["choices"]]
            for entry in group]
    settings = []
    for profile, preload, mode, allocation in product(
            spec["branch_orders"], spec["preload_options"], spec["width_modes"], spec["allocations"]):
        deps = branch_dependencies(len(rows), profile)
        parts = row_allocations(rows, spec["shared_panels"], spec["preload_rows"], preload, mode, allocation)
        peak, order = minimum_peak(deps, parts)
        settings.append(dict(config=[profile, preload, mode, allocation], capacity=peak, order=order))
    return dict(keys=[row["labels"] for row in group], fixture=group[0]["fixture"], cases=settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    parent = json.loads(frozen(spec, "admission_protocol"))
    groups = cohorts(source_rows(parent), spec["cohort_size"])
    result = [compare(group[:spec["rows_per_case"]], spec) for group in groups]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Computed exact fan-out completion capacity on", len(result), "cohorts", flush=True)


if __name__ == "__main__":
    main()
