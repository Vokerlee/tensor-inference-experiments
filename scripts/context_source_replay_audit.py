"""Independent request oracle and timestamp-heap LRU verification.

No candidate layout, request generator or cache simulator is imported. This
verifies an associative request inventory, not realizable cache bank capacity.
"""

from collections import Counter
import hashlib
import heapq
import struct


def expected_requests(plan):
    p = plan
    h, w, c = p["height"], p["width"], p["channels"]
    cells = c // 128
    stride = 128 // p["packing"] + int(p["packing"] == 2)
    reduction = p["reduction_channels"] // 128
    b = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
    spatial = [(y, x) for y in range(0, h - 2, 2) for x in range(0, w - 2, 2)]
    payload = {}
    for first in range(0, cells, reduction):
        group = first // reduction
        for index, (y, x) in enumerate(spatial):
            origins = [
                (iy, ix, ((iy * w + ix) * cells + cell) * stride)
                for iy in range(y, min(y + 4, h))
                for ix in range(x, min(x + 4, w))
                for cell in range(first, min(first + reduction, cells))
            ]
            if p["packing"] == 2:
                payload[group, index, -1] = tuple(
                    base + stride - 1 for _, _, base in origins
                )
            for i, row in enumerate(b):
                for j, column in enumerate(b):
                    payload[group, index, 4 * i + j] = tuple(
                        word
                        for iy, ix, base in origins
                        if row[iy - y] and column[ix - x]
                        for word in range(base, base + stride)
                    )
    descriptors = [
        (panel, group, window, plane)
        for panel in range(p["output_panels"])
        for group, window, plane in payload
    ]

    def key(d):
        panel, group, window, plane = d
        suffix = (int(plane >= 0), plane % 4, plane // 4) if plane >= 0 else (0, 0, 0)
        return (
            (panel, group, *suffix, window)
            if p["order"] == "weight-context"
            else (panel, group, window, *suffix)
        )

    for d in sorted(descriptors, key=key):
        yield d, payload[d[1:]]


def audit(plan, cache_words, result, *, banks=128, bus_words=128):
    resident, heap = {}, []
    timestamp = hits = misses = total = metadata = tasks = headers = switches = 0
    bus_steps = bank_steps = largest = 0
    distinct = set()
    digest = hashlib.sha256()
    previous = None
    for descriptor, words in expected_requests(plan):
        panel, group, window, plane = descriptor
        digest.update(struct.pack("<5i", *descriptor, len(words)))
        digest.update(struct.pack("<" + "I" * len(words), *words))
        tasks += 1
        headers += int(plane == -1)
        if plane != -1:
            context = panel, group, plane
            switches += int(previous != context)
            previous = context
        total += len(words)
        largest = max(largest, len(words))
        bus = (len(words) + bus_words - 1) // bus_words
        bus_steps += bus
        bank_steps += max(bus, max(Counter(word % banks for word in words).values()))
        for word in words:
            timestamp += 1
            distinct.add(word)
            stride = 128 // plan["packing"] + int(plan["packing"] == 2)
            metadata += int(plan["packing"] == 2 and word % stride == stride - 1)
            if word in resident:
                hits += 1
            else:
                misses += 1
                if len(resident) == cache_words:
                    while True:
                        old_time, victim = heapq.heappop(heap)
                        if resident.get(victim) == old_time:
                            del resident[victim]
                            break
            resident[word] = timestamp
            heapq.heappush(heap, (timestamp, word))
            # Bound stale timestamps even when the complete source fits.
            if len(heap) > 2 * len(resident) + 1:
                heap = [(time, value) for value, time in resident.items()]
                heapq.heapify(heap)
    windows = ((plan["height"] - 1) // 2) * ((plan["width"] - 1) // 2)
    expected = dict(
        request_sha256=digest.hexdigest(),
        requests=tasks,
        common_header_requests=headers,
        coordinate_requests=tasks - headers,
        weight_context_actions=switches,
        source_words=plan["height"]
        * plan["width"]
        * (plan["channels"] // 128)
        * stride,
        unique_requested_words=len(distinct),
        source_read_words=misses,
        cache_hit_words=hits,
        delivery_words=total,
        delivery_metadata_words=metadata,
        maximum_request_words=largest,
        global_bus_steps_lower_bound=(total + bus_words - 1) // bus_words,
        serial_request_bus_steps_lower_bound=bus_steps,
        serial_source_bank_steps_lower_bound=bank_steps,
        common_header_state_bytes=(
            (2 * windows if plan["order"] == "weight-context" else 2)
            if plan["packing"] == 2
            else 0
        ),
        contains_hardware_timing_or_energy=False,
    )
    assert result == expected, {
        key: (result.get(key), value)
        for key, value in expected.items()
        if result.get(key) != value
    }
    return dict(
        requests_checked=tasks,
        word_deliveries_checked=total,
        request_sha256=digest.hexdigest(),
    )
