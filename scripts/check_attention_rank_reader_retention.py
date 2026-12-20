"""Audit whether probability-derived reader sets can release exact V panels."""

import argparse
from collections import Counter
import heapq
from hashlib import sha256
import json
from math import ceil, sqrt
from pathlib import Path

from attention_value_certificate import PROTOCOL, heads


KEYS_PER_PANEL = 128
VALUE_PORT = 256
SCORE_PORT = 16
TOP_COUNTS = (16, 64)
HEAP_ENTRY_BYTES = 8
VALUE_WORD_BYTES = 4


def amount(count, width):
    return count * width * VALUE_WORD_BYTES


def contributions(probabilities, values, support):
    mass = sum(probabilities[i] for i in support)
    assert mass > 0
    return mass, [sum(probabilities[i] * values[i][col] for i in support)
                  for col in range(len(values[support[0]]))]


def error(left, right):
    left_mass, a = left
    right_mass, b = right
    reference = sum((x * right_mass)**2 for x in a)
    difference = sum((x * right_mass - y * left_mass)**2 for x, y in zip(a, b, strict=True))
    return sqrt(difference / reference) if reference else (0 if not difference else None)


def streaming_support(probabilities, count):
    """Report panel support after each exact prefix top-k update."""
    heaps = [[] for _ in probabilities]
    n = len(probabilities[0])
    support, discarded = [], set()
    for start in range(0, n, KEYS_PER_PANEL):
        stop = min(start + KEYS_PER_PANEL, n)
        for row, heap in zip(probabilities, heaps, strict=True):
            for i in range(start, stop):
                record = row[i], -i
                if len(heap) < count:
                    heapq.heappush(heap, record)
                elif record > heap[0]:
                    heapq.heapreplace(heap, record)
        active = {-i // KEYS_PER_PANEL for heap in heaps for _, i in heap}
        assert active.isdisjoint(discarded)
        discarded.update(set(range(ceil(stop / KEYS_PER_PANEL))) - active)
        support.append(sorted(active))
    positions = [sorted(-i for _, i in heap) for heap in heaps]
    expected = [sorted(sorted(range(n), key=lambda i: (-row[i], i))[:count]) for row in probabilities]
    assert positions == expected
    return support, positions


def lifetime(active, sizes, queries, scenario):
    """Price V in one on-chip arena before consuming any final exact support."""
    cumulative = 0
    writes = []
    observed = []
    for size in sizes:
        cumulative += size
        writes.append(ceil(cumulative / VALUE_PORT))
    score_time = 0
    for i, size in enumerate(sizes):
        # Grant an independent, simultaneous score stream at V publication.
        # This prices reading the score packet and latching its support.
        # Updating the heap itself is optimistically hidden within that scan.
        lanes = size // (sizes[0] // KEYS_PER_PANEL)
        score_time = max(score_time, writes[i]) + ceil(lanes * queries / SCORE_PORT) + 1
        observed.append(score_time)
    resident = set()
    events = []
    for i in range(len(sizes)):
        # Make room for a full incoming panel before its first write.
        events.append((writes[i-1] if i else 0, 1, i))
    if scenario == "terminal":
        events.append((observed[-1], 0, len(sizes) - 1))
    else:
        events.extend((tick, 0, i) for i, tick in enumerate(observed))
    peak = 0
    retired = 0
    before_last = 0
    for tick, arrival, i in sorted(events):
        if arrival:
            resident.add(i)
            peak = max(peak, sum(sizes[j] for j in resident))
        else:
            victims = {j for j in resident if j <= i and j not in active[i]}
            retired += len(victims)
            if tick < observed[-1]:
                before_last += len(victims)
            resident.difference_update(victims)
    assert resident == set(active[-1])
    return dict(peak=peak, terminal=observed[-1], retired=retired, before_terminal=before_last,
                end_bytes=sum(sizes[i] for i in resident))


def evaluate(key, probabilities, values):
    n, width = len(values), len(values[0])
    sizes = [amount(min(KEYS_PER_PANEL, n-i), width) for i in range(0, n, KEYS_PER_PANEL)]
    dense_positions = [[i for i, value in enumerate(row) if value != 0] for row in probabilities]
    dense = [contributions(row, values, range(n)) for row in probabilities]
    assert dense == [contributions(row, values, support)
                     for row, support in zip(probabilities, dense_positions, strict=True)]
    dense_live = sorted({i // KEYS_PER_PANEL for support in dense_positions for i in support})
    dense_prefix = [[j for j in dense_live if j <= i] for i in range(len(sizes))]
    # An optimistic fixed pipeline consumes a dense panel as soon
    # as the matching P service ends. It pays the same intake and
    # scan and adds no matrix service. Keep the four result vectors.
    colocated = lifetime([[] for _ in sizes], sizes, len(probabilities), "streamed")
    accumulator_bytes = len(probabilities) * width * VALUE_WORD_BYTES
    record = dict(head=key, panels=len(sizes), bytes=sizes, dense_used=dense_live,
                  dense_terminal=lifetime(dense_prefix, sizes, len(probabilities), "terminal"),
                  dense_streamed=lifetime(dense_prefix, sizes, len(probabilities), "streamed"),
                  dense_colocated_ideal_bytes=colocated["peak"] + accumulator_bytes,
                  accumulator_bytes=accumulator_bytes, top={})
    for count in TOP_COUNTS:
        active, positions = streaming_support(probabilities, count)
        # Reconstruct the V reads through the final resident panel list.
        # This does not substitute a different value when a read is omitted.
        kept = {i: row for i, row in enumerate(values) if i // KEYS_PER_PANEL in active[-1]}
        expected = [contributions(row, values, support)
                    for row, support in zip(probabilities, positions, strict=True)]
        actual = [contributions(row, kept, support)
                  for row, support in zip(probabilities, positions, strict=True)]
        assert expected == actual
        record["top"][count] = dict(
            support=active,
            terminal=lifetime(active, sizes, len(probabilities), "terminal"),
            streamed=lifetime(active, sizes, len(probabilities), "streamed"),
            selector_bytes=count * len(probabilities) * HEAP_ENTRY_BYTES,
            extra_credit_bytes=2 * len(sizes),
            dense_relative_errors=[error(a, b) for a, b in zip(dense, actual, strict=True)],
        )
    return record


def common_layout(rows):
    """Give the fixed no-backing control hindsight across captured heads."""
    by_resolution = {}
    for entry in rows:
        resolution, _, _ = entry["head"]
        by_resolution.setdefault(resolution, []).append(entry)
    result = {}
    for resolution, cohort in by_resolution.items():
        sizes = cohort[0]["bytes"]
        assert all(row["bytes"] == sizes for row in cohort)
        exact = {}
        for call in sorted({row["head"][1] for row in cohort}):
            panels = set().union(*(set(row["dense_used"]) for row in cohort if row["head"][1] == call))
            exact[call] = dict(panels=sorted(panels), bytes=sum(sizes[i] for i in panels))
        result[resolution] = dict(dense_by_call=exact)
        for count in TOP_COUNTS:
            common = set().union(*(row["top"][count]["support"][-1] for row in cohort))
            # Final exact support union is a lower bound for any fixed
            # no-backing plan across this capture. No intake or staging is
            # charged to this deliberately optimistic fixed control.
            result[resolution][str(count)] = dict(panels=sorted(common), bytes=sum(sizes[i] for i in common),
                                             individually=Counter(len(row["top"][count]["support"][-1])
                                                                  for row in cohort))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    # The original capture contains twelve calls and six heads at each
    # size. Use every digest-checked case, keeping the previous protocol's
    # subset as the comparison that motivated the extension.
    spec = json.loads(protocol)
    initial = {(call, head) for call in spec["calls"] for head in spec["heads"]}
    complete = dict(spec, calls=list(range(12)), heads=list(range(6)))
    rows = [dict(evaluate(key, p, v), initial=tuple(key[1:]) in initial)
            for key, p, v, _, _ in heads(complete)]
    assert len(rows) == 144
    args.output.write_text(json.dumps(dict(protocol_sha256=sha256(protocol).hexdigest(),
                                          packed_keys=KEYS_PER_PANEL, value_word_bytes=VALUE_WORD_BYTES, records=rows, fixed=common_layout(rows)),
                                      separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
