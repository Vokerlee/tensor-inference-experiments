"""Declared GLU cache trace with partial retention, bypass and dead-line hints.

This is a traffic reference, not a simulator of bank service, cycles or energy.
All storage formats decode to the same BF16 matrix geometry; quality is untested.
"""

from array import array
from collections import Counter
from dataclasses import dataclass
import heapq
import math


LINE = 256


@dataclass(frozen=True)
class Trace:
    events: array
    kinds: bytes
    phases: tuple[tuple[str, int, int], ...]
    rows: int
    channels: int
    hidden: int
    bits: int
    cache_lines: int
    reservations: dict


def build_trace(rows: int, spatial_width: int, *, channels: int = 1152,
                hidden: int = 2880, bits: int = 16) -> Trace:
    if min(rows, spatial_width, channels, hidden) < 1 or channels % 128 or hidden % 64:
        raise ValueError("positive dimensions with C128/H64 alignment required")
    if rows % spatial_width or bits not in (4, 6, 8, 16):
        raise ValueError("complete spatial rows and a declared storage width required")
    reservations = dict(rhs_tile=128 * 128 * 2, depthwise_lines=3 * spatial_width * 128 * 2,
                        depthwise_weights=9 * 128 * 2, biases=2 * 128 * 2,
                        staging=7 * LINE)
    cache_lines = (2 * 1024**2 - sum(reservations.values())) // LINE
    if cache_lines < 0 or rows * 128 * 4 + 512 > 2 * 1024**2:
        raise ValueError("declared ARG/RES reservations do not fit")
    kinds = bytearray([0] * (rows * (channels // 128)))
    events, phases = array("i"), []
    planes = []

    def allocate(kind, size):
        start = len(kinds)
        count = math.ceil(size / LINE)
        kinds.extend([kind] * count)
        return start, count

    def read(identifier):
        events.append(identifier + 1)

    def write(identifier):
        events.append(-identifier - 1)

    for group in range(hidden // 64):
        start = len(events)
        for k in range(channels // 128):
            for row in range(rows):
                read(k * rows + row)
        codes = allocate(1, rows * 64 * bits // 8)
        scales = allocate(2, 2 * rows) if bits < 16 else (len(kinds), 0)
        planes.append((codes, scales))
        for base, count in (codes, scales):
            for offset in range(count):
                write(base + offset)
        phases.append((f"producer-{group}", start, len(events)))
    for output_panel in range(math.ceil(channels / 128)):
        start = len(events)
        for pair in range(0, len(planes), 2):
            last_code, last_scale = [-1, -1], [-1, -1]
            for row in range(rows):
                for lane, (codes, scales) in enumerate(planes[pair:pair + 2]):
                    row_bytes = 64 * bits // 8
                    first, last = row * row_bytes // LINE, ((row + 1) * row_bytes - 1) // LINE
                    for offset in range(first, last + 1):
                        if offset > last_code[lane]:
                            read(codes[0] + offset)
                            last_code[lane] = offset
                    if scales[1]:
                        offset = row * 2 // LINE
                        if offset > last_scale[lane]:
                            read(scales[0] + offset)
                            last_scale[lane] = offset
        phases.append((f"consumer-{output_panel}", start, len(events)))
    return Trace(events, bytes(kinds), tuple(phases), rows, channels, hidden,
                 bits, cache_lines, reservations)


def simulate(trace: Trace, policy: str, capacity: int | None = None) -> dict:
    """Four eviction controls; future-distance is NOT a dirty-I/O optimum."""
    if policy not in ("lru", "mru", "reuse_credit", "future_distance"):
        raise ValueError("unknown replacement policy")
    capacity = trace.cache_lines if capacity is None else capacity
    if capacity < 0:
        raise ValueError("negative capacity")
    remaining = array("i", [0]) * len(trace.kinds)
    next_at = array("i", [-1]) * len(trace.events)
    future = array("i", [-1]) * len(trace.kinds)
    for index in range(len(trace.events) - 1, -1, -1):
        event = trace.events[index]
        identifier = abs(event) - 1
        next_at[index] = future[identifier]
        future[identifier] = index
        if event > 0:
            remaining[identifier] += 1
    # Originals start in general memory; generated Z lines do not.
    backed = bytearray(kind == 0 for kind in trace.kinds)
    entries, heap = {}, []
    totals, phase_counts = Counter(), []
    phase_index = 0
    current = Counter()
    peak = 0

    def count(name, kind, amount=1):
        for target in (totals, current):
            target[name] += amount
            target[name + "_" + ("source", "code", "scale")[kind]] += amount

    def key(identifier, dirty, stamp):
        if policy == "lru":
            return (stamp, 0)
        if policy == "mru":
            return (-stamp, 0)
        if policy == "reuse_credit":
            return (remaining[identifier] + int(dirty), -stamp)
        return (-int(future[identifier]), 0)

    def insert(identifier, dirty, stamp):
        value = key(identifier, dirty, stamp)
        entries[identifier] = (dirty, stamp, value)
        heapq.heappush(heap, (value, stamp, identifier))

    def worst():
        while heap:
            value, stamp, identifier = heap[0]
            if identifier in entries and entries[identifier][1:] == (stamp, value):
                return value, identifier
            heapq.heappop(heap)
        raise AssertionError("nonempty cache requires a live eviction entry")

    for stamp, event in enumerate(trace.events):
        identifier = abs(event) - 1
        kind = trace.kinds[identifier]
        future[identifier] = next_at[stamp]
        if event > 0:
            remaining[identifier] -= 1
            count("reads", kind)
            if identifier in entries:
                count("hits", kind)
                dirty = entries[identifier][0]
                if remaining[identifier] == 0:
                    del entries[identifier]
                    count("dead_dirty_discards" if dirty else "dead_clean_discards", kind)
                else:
                    insert(identifier, dirty, stamp)
                dirty = None  # The existing entry was handled completely.
            else:
                assert backed[identifier], "read of an unbacked generated line"
                count("misses", kind)
                count("general_reads", kind)
                dirty = False
        else:
            assert kind != 0 and not backed[identifier] and identifier not in entries
            count("generated_writes", kind)
            dirty = True

        if dirty is not None:
            admit = remaining[identifier] > 0 and capacity > 0
            victim = None
            if admit and len(entries) >= capacity:
                victim_key, victim = worst()
                if policy in ("reuse_credit", "future_distance") and key(identifier, dirty, stamp) <= victim_key:
                    admit = False
            if admit:
                if victim is not None:
                    was_dirty = entries.pop(victim)[0]
                    count("evictions", trace.kinds[victim])
                    if was_dirty:
                        count("general_writes", trace.kinds[victim])
                        backed[victim] = True
                insert(identifier, dirty, stamp)
                count("cache_line_writes", kind)
            else:
                count("bypasses", kind)
                if dirty and remaining[identifier] > 0:
                    count("general_writes", kind)
                    backed[identifier] = True
            peak = max(peak, len(entries))
        assert len(entries) <= capacity
        if len(heap) > 4 * max(1, capacity):
            heap = [(value, saved_stamp, item) for item, (_, saved_stamp, value) in entries.items()]
            heapq.heapify(heap)
        if stamp + 1 == trace.phases[phase_index][2]:
            phase_counts.append(dict(phase=trace.phases[phase_index][0], counters=dict(current),
                                     resident_lines=len(entries)))
            phase_index += 1
            current.clear()
    assert not entries and all(value == 0 for value in remaining)
    assert totals["reads"] == totals["hits"] + totals["misses"]
    assert totals["general_writes_source"] == 0
    assert totals["general_writes"] <= totals["generated_writes"]
    return dict(policy=policy, capacity_lines=capacity, peak_resident_lines=peak,
                counters=dict(totals), phases=phase_counts,
                general_read_bytes=LINE * totals["general_reads"],
                general_write_bytes=LINE * totals["general_writes"])
