"""Invert a fan-out capacity constraint into one threshold on an imminent write."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from ltx_late_vector_admission import PAYLOAD, cohorts, frozen, source_rows
from receiver_last_use_capacity import Allocation, branch_dependencies, minimum_peak


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/receiver-size-threshold-20261216/protocol.json"
WIDE = PAYLOAD[-1]


@dataclass(frozen=True)
class Transition:
    following: int
    peak: int
    resident: bool
    read: bool


def prefix_transitions(predecessors, allocations, target):
    """Expand legal consumer prefixes and tag the target's lifetime per edge."""
    states = {0: []}
    readers = allocations[target].readers
    terminal = (1 << len(predecessors)) - 1
    for done in range(terminal):
        if done not in states:
            continue
        live = sum(item.stored + (item.remaining if item.readers & done else 0)
                   for item in allocations if item.readers & ~done)
        for node, required in enumerate(predecessors):
            step = 1 << node
            if done & step or required & ~done:
                continue
            fill = sum(item.remaining for item in allocations
                       if item.readers & step and not item.readers & done)
            following = done | step
            states[done].append(Transition(
                following, live + fill, bool(readers & ~done), bool(readers & following)))
            states.setdefault(following, [])
    return states, terminal


def size_threshold(initial, transitions, terminal, upper, capacity):
    """Largest safe write size, or -1 when even a zero-byte write is unsafe."""
    best = {0: initial}
    for done in sorted(transitions):
        if done not in best:
            continue
        for edge in transitions[done]:
            if edge.resident:
                shifted = edge.peak - (upper if edge.read else 0)
            elif edge.peak > capacity:
                continue
            else:
                shifted = 0
            value = max(best[done], shifted)
            if value < best.get(edge.following, float("inf")):
                best[edge.following] = value
    return max(-1, min(upper, capacity - best.get(terminal, capacity + 1)))


def build_allocations(rows, preload, shared, allocation):
    items = []
    owners = []
    for row, (sizes, prefix) in enumerate(zip(rows, preload, strict=True)):
        a = 1 << row
        b = 1 << (len(rows) + row)
        regions = [(0, len(sizes), a | b)]
        if allocation == "split_at_last_use":
            regions = [(0, shared, a | b), (shared, len(sizes), a)]
        for start, stop, readers in regions:
            stored_end = min(stop, max(start, prefix))
            items.append(Allocation(sum(sizes[start:stored_end]), (stop - stored_end) * WIDE, readers))
            if start <= prefix < stop:
                owners.append(len(items) - 1)
    assert len(owners) == len(rows)
    return items, owners


def compare(group, spec):
    rows = [[PAYLOAD[code] for code in entry["policies"][spec["tolerance"]]["prefix"]["choices"]]
            for entry in group]
    settings = []
    for profile, preload, allocation in product(
            spec["branch_orders"], spec["preload_layouts"], spec["allocations"]):
        deps = branch_dependencies(len(rows), profile)
        parts, owners = build_allocations(rows, preload, spec["shared_panels"], allocation)
        base, _ = minimum_peak(deps, parts)
        initial = sum(part.stored for part in parts)
        graphs = [prefix_transitions(deps, parts, owner) for owner in owners]
        for offset in spec["capacity_offsets"]:
            capacity = base + offset
            choices = []
            for row, (graph, terminal) in enumerate(graphs):
                threshold = size_threshold(initial, graph, terminal, WIDE, capacity)
                scratch = [max(-1, min(threshold, capacity - initial - cost))
                           for cost in spec["scratch_bytes"]]
                choices.append([rows[row][preload[row]], threshold, *scratch])
            settings.append(dict(config=[profile, preload, allocation, offset],
                                 capacity=capacity, before=initial, choices=choices))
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
    print("Computed issued-panel size thresholds on", len(result), "cohorts", flush=True)


if __name__ == "__main__":
    main()
