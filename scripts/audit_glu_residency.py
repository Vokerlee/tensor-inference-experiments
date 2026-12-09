"""Independent sorted-list replay of GLU line residency, without producer imports."""

import argparse
from array import array
import bisect
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def trace_for(rows, bits):
    events = array("i")
    kinds = bytearray(rows * 9)
    phases = []
    planes = []
    for group in range(45):
        start = len(events)
        events.extend(identifier + 1 for identifier in range(rows * 9))
        code_count = (rows * 64 * bits // 8 + 255) // 256
        scale_count = (rows * 2 + 255) // 256 if bits != 16 else 0
        code_start = len(kinds)
        kinds.extend([1] * code_count)
        scale_start = len(kinds)
        kinds.extend([2] * scale_count)
        planes.append((code_start, scale_start, scale_count))
        events.extend(-identifier - 1 for identifier in range(code_start, len(kinds)))
        phases.append((f"producer-{group}", start, len(events)))
    for panel in range(9):
        start = len(events)
        for pair in range(0, 45, 2):
            seen = set()
            for row in range(rows):
                for code, scale, scale_count in planes[pair:pair + 2]:
                    low = row * 64 * bits // 8
                    high = low + 64 * bits // 8 - 1
                    required = [code + offset for offset in range(low // 256, high // 256 + 1)]
                    if scale_count:
                        required.append(scale + row * 2 // 256)
                    for identifier in required:
                        if identifier not in seen:
                            seen.add(identifier)
                            events.append(identifier + 1)
        phases.append((f"consumer-{panel}", start, len(events)))
    return events, kinds, phases


def reference(events, kinds, phases, policy, capacity):
    remaining = Counter(event - 1 for event in events if event > 0)
    next_positions = array("i", [-1]) * len(events)
    future = {}
    for index in range(len(events) - 1, -1, -1):
        identifier = abs(events[index]) - 1
        next_positions[index] = future.get(identifier, -1)
        future[identifier] = index
    backing = {identifier for identifier, kind in enumerate(kinds) if kind == 0}
    # There is no stored dirty bit: these immutable generated lines are dirty
    # exactly while they have never acquired general-memory backing.
    resident, ordered = {}, []
    total, current = Counter(), Counter()
    phase_index, peak = 0, 0
    phase_records = []

    def count(name, identifier):
        suffix = ("source", "code", "scale")[kinds[identifier]]
        for counter in (total, current):
            counter[name] += 1
            counter[name + "_" + suffix] += 1

    def remove(identifier):
        key = resident.pop(identifier)
        index = bisect.bisect_left(ordered, key)
        assert ordered[index] == key
        ordered.pop(index)

    for index, event in enumerate(events):
        identifier = abs(event) - 1
        future[identifier] = next_positions[index]
        if event > 0:
            remaining[identifier] -= 1
            count("reads", identifier)
            was_hit = identifier in resident
            count("hits" if was_hit else "misses", identifier)
            if was_hit:
                remove(identifier)
                if remaining[identifier] == 0:
                    count("dead_clean_discards" if identifier in backing else "dead_dirty_discards", identifier)
                    # Do not count a hit's metadata update as a data write.
                    should_store = False
                else:
                    should_store = True
            else:
                assert identifier in backing
                count("general_reads", identifier)
                should_store = remaining[identifier] > 0
        else:
            assert identifier not in resident and identifier not in backing
            count("generated_writes", identifier)
            was_hit = False
            should_store = remaining[identifier] > 0
        dirty = identifier not in backing
        if policy == "lru":
            key = (index, 0, identifier)
        elif policy == "mru":
            key = (-index, 0, identifier)
        elif policy == "reuse_credit":
            key = (remaining[identifier] + int(dirty), -index, identifier)
        else:
            key = (-future[identifier], 0, identifier)
        admit = should_store and capacity > 0
        if admit and len(resident) == capacity and policy in ("reuse_credit", "future_distance"):
            admit = key[:2] > ordered[0][:2]
        if admit:
            if len(resident) == capacity:
                victim = ordered[0][2]
                remove(victim)
                count("evictions", victim)
                if victim not in backing:
                    backing.add(victim)
                    count("general_writes", victim)
            resident[identifier] = key
            bisect.insort(ordered, key)
            if not was_hit:
                count("cache_line_writes", identifier)
            peak = max(peak, len(resident))
        elif not was_hit:
            count("bypasses", identifier)
            if dirty and should_store:
                backing.add(identifier)
                count("general_writes", identifier)
        if index + 1 == phases[phase_index][2]:
            phase_records.append(dict(phase=phases[phase_index][0], counters=dict(current),
                                      resident_lines=len(resident)))
            phase_index += 1
            current.clear()
    assert not resident and not ordered
    return dict(counters=dict(total), phases=phase_records, peak_resident_lines=peak,
                general_read_bytes=256 * total["general_reads"],
                general_write_bytes=256 * total["general_writes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    assert report["status"] == "complete" and len(report["cases"]) == 8
    checked = 0
    for case in report["cases"]:
        events, kinds, phases = trace_for(case["rows"], case["bits"])
        encoded = array("i", events)
        if sys.byteorder != "little":
            encoded.byteswap()
        assert hashlib.sha256(encoded.tobytes()).hexdigest() == case["event_sha256"]
        assert hashlib.sha256(kinds).hexdigest() == case["kind_sha256"]
        assert len(events) == case["event_count"] and len(kinds) == case["objects"]
        for saved in case["policies"]:
            policy = saved["policy"]
            actual = reference(events, kinds, phases, "lru" if policy in ("no_cache", "unbounded") else policy,
                               saved["capacity_lines"])
            for name, value in actual.items():
                assert saved[name] == value, (case["rows"], case["bits"], policy, name)
            checked += 1
        assert case["fixed_matrix_vectors"] == case["rows"] * (45 * 9 + 23 * 9)
        print(json.dumps(dict(rows=case["rows"], bits=case["bits"], policies_checked=6)), flush=True)
    result = dict(status="complete", cases=8, policies=checked, full_phase_counters_replayed=True,
                  independent_event_generation=True, hardware_energy_or_quality_checked=False)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
