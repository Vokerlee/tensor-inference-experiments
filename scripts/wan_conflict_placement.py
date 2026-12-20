"""Price static bank domains for already scheduled Wan source lifetimes."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import gzip
from itertools import product
import json
from pathlib import Path

from wan_port_separated_readiness import PortCalendar
from wan_subframe_last_read import CHUNK, PARTS, ROOT, Scenario


ARCHIVE = ROOT / "reports/statistics/2026-12-20-wan-port-readiness/result.json.gz"


def inventory(model, calendar):
    count = len(model.arrivals)
    last = [None] * count
    edges = set()
    done = [0] * len(model.jobs)
    workspace = 0
    for start, read_end, finish, (idx, first, stop), peak, _ in calendar:
        job = model.jobs[idx]
        assert done[idx] == first
        raw = model.source_live(bisect_right(model.arrivals, finish), tuple(done))
        assert 0 <= raw <= peak
        workspace = max(workspace, peak - raw)
        for frame, part in product(job.frames, range(first, stop)):
            source = frame * PARTS + part
            assert model.completions[source] <= start
            last[source] = finish
            for sink, (arrive, end) in enumerate(zip(model.arrivals, model.completions)):
                if start < end and arrive < read_end:
                    assert source != sink
                    edges.add(tuple(sorted((source, sink))))
        done[idx] = stop
    assert tuple(done) == model.sizes and all(end is not None for end in last)
    live = []
    for tick in model.arrivals:
        mask = sum(1 << i for i, (start, end) in enumerate(zip(model.arrivals, last))
                   if start <= tick <= end)
        live.append(mask)
    # A peak can increase only at a write reservation. Remove subsets
    # because each domain's slot count is monotone in the live set.
    maximal = tuple(sorted({mask for mask in live if not any(mask != larger and mask & larger == mask
                                                             for larger in live)}))
    return last, sorted(edges), maximal, workspace


def components(count, edges):
    graph = defaultdict(list)
    for a, b in edges:
        graph[a].append(b)
        graph[b].append(a)
    label = {}
    groups = []
    for root in range(count):
        if root in label:
            continue
        label[root] = 0
        pending = [root]
        sides = [0, 0]
        while pending:
            current = pending.pop()
            side = label[current]
            sides[side] |= 1 << current
            for other in graph[current]:
                if other not in label:
                    label[other] = 1 - side
                    pending.append(other)
                elif side == label[other]:
                    return None
        groups.append(sides)
    return groups


def physical_slots(arrivals, last, mask):
    slot_ends = []
    assignment = {}
    for i, (start, end) in enumerate(zip(arrivals, last)):
        if not (mask & (1 << i)):
            continue
        slot = next((idx for idx, released in enumerate(slot_ends) if released < start), len(slot_ends))
        if slot == len(slot_ends):
            slot_ends.append(end)
        else:
            slot_ends[slot] = end
        assignment[i] = slot
    return len(slot_ends), assignment


def three_domains(count, edges, live):
    neighbors = [0] * count
    for a, b in edges:
        neighbors[a] |= 1 << b
        neighbors[b] |= 1 << a
    order = sorted(range(count), key=lambda x: -neighbors[x].bit_count())
    floor = max(window.bit_count() for window in live)
    best = None
    visits = 0

    def assign(depth, masks, peaks):
        nonlocal best, visits
        visits += 1
        if best is not None and max(floor, sum(peaks)) >= best[0]:
            return
        if depth == count:
            best = sum(peaks), masks, peaks
            return
        vertex = order[depth]
        for domain, mask in enumerate(masks):
            if neighbors[vertex] & mask:
                continue
            new = mask | (1 << vertex)
            next_masks = masks[:domain] + (new,) + masks[domain + 1:]
            peak = max((new & window).bit_count() for window in live)
            next_peaks = peaks[:domain] + (peak,) + peaks[domain + 1:]
            assign(depth + 1, next_masks, next_peaks)
            if not mask:
                break

    assign(0, (0, 0, 0), (0, 0, 0))
    return best, visits


def witness(model, last, edges, masks, peaks):
    addresses = [physical_slots(model.arrivals, last, mask) for mask in masks]
    assert tuple(n for n, _ in addresses) == peaks
    assert all(not (mask & (1 << a) and mask & (1 << b)) for a, b in edges for mask in masks)
    return [positions for _, positions in addresses]


def place(model, calendar):
    last, edges, live, workspace = inventory(model, calendar)
    common = dict(workspace=workspace, conflicting_pairs=edges,
                  one_domain_source_slots=max(x.bit_count() for x in live))
    groups = components(len(last), edges)
    if groups is None:
        common["two_domain_status"] = "odd_cycle"
        choice, visits = three_domains(len(last), edges, live)
        if choice is None:
            return dict(**common, three_domain_status="infeasible", visited_assignments=visits)
        slots, masks, peaks = choice
        return dict(**common, three_domain_status="placed", visited_assignments=visits,
                    bank_source_slots=peaks, total_bytes=workspace + slots * CHUNK,
                    address_witness=witness(model, last, edges, masks, peaks))
    lowest = None
    tested = 0
    for orientations in product((0, 1), repeat=len(groups) - 1):
        chosen = sum(sides[side] for sides, side in zip(groups, (0, *orientations)))
        other = ((1 << len(last)) - 1) ^ chosen
        peaks = (max((window & chosen).bit_count() for window in live),
                 max((window & other).bit_count() for window in live))
        tested += 1
        score = (sum(peaks), max(peaks), chosen)
        if lowest is None or score < lowest[0]:
            lowest = score, chosen, other, peaks
    _, bank_a, bank_b, peaks = lowest
    return dict(**common, two_domain_status="placed", colorings=tested, bank_source_slots=peaks,
                total_bytes=workspace + sum(peaks) * CHUNK,
                address_witness=witness(model, last, edges, (bank_a, bank_b), peaks))


def run():
    archive = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    results = []
    for route, separation in (("winograd", 48), ("winograd", 128), ("direct", 48)):
        variants = [row for row in archive["cases"] if row["route"] == route
                    and row["scenario"]["separation"] == separation and row["split"]]
        separate = next(row for row in variants if not row["shared"])
        shared = next(row for row in variants if row["shared"])
        model = PortCalendar(route, Scenario(**separate["scenario"]), True, False)
        kinds = ["capacity_floor", "result"] if (route, separation) == ("winograd", 48) else ["result"]
        for name in kinds:
            reference = separate[name]
            placed = place(model, reference["calendar"])
            results.append(dict(route=route, separation=separation, calendar=name, independent=reference["finish"],
                                pooled_peak=reference["peak"], shared_best_16k=shared["result"]["finish"],
                                shared_min_capacity=shared["capacity_floor"]["peak"], **placed))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
