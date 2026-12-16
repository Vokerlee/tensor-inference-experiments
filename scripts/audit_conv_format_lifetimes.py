"""Audit persistent feeder schedules with residual circulations and state controls."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-format-lifetimes-20261216/protocol.json"


def pinned(spec, field):
    path = ROOT / spec[field]
    assert sha256(path.read_bytes()).hexdigest() == spec[f"{field}_sha256"]
    return path


def unpack(spec, field, identity):
    with zipfile.ZipFile(pinned(spec, field)) as archive:
        raw = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert raw["protocol_sha256"] == identity
    return raw["cases"]


def trace(masks, owners, order):
    copies = [(pixel, r, c) for pixel in range(4) for r in range(3) for c in range(3)]
    if order == "tap-major":
        copies = sorted(copies, key=lambda item: (item[1], item[2], item[0]))
    events = []
    for pixel, r, c in copies:
        source = (pixel // 2 + r) * 4 + pixel % 2 + c
        if owners is not None:
            narrow = bool(owners & (1 << source))
        else:
            narrow = bool(masks[pixel] & (1 << (3 * r + c)))
        events.append((source, narrow))
    return events


def reconstruct(events, acquire, wide_size, narrow_size, owners):
    footprints = [0] * (len(events) + 1)
    intervals, mixed, calls = [], 0, 0
    for owner in range(owners):
        used = [(index, bit) for index, (source, bit) in enumerate(events) if source == owner]
        native = [index for index, bit in used if not bit]
        reduced = [index for index, bit in used if bit]
        first = 0 if acquire == "eager" else used[0][0]
        if native:
            last = native[-1]
            for cut in range(first, last + 1):
                footprints[cut] += wide_size
            if reduced:
                mixed += 1
                following = [position for position in reduced if position > last]
                uses = [position + 1 for position in reduced if position < last]
                if following:
                    uses.append(last + 1)
                    for cut in range(last + 1, following[-1] + 1):
                        footprints[cut] += narrow_size
                calls += len(uses)
                intervals.extend([left, right, owner] for left, right in zip(uses, uses[1:]))
        else:
            calls += 1
            for cut in range(first, reduced[-1] + 1):
                footprints[cut] += narrow_size
    return footprints, intervals, calls, mixed


def feasible_optimum(intervals, capacity, selected):
    """No negative-cost residual cycle can improve the selected interval packing."""
    selected = set(selected)
    occupancy = [0] * len(capacity)
    edges = []
    for index, (start, end, _) in enumerate(intervals):
        if index in selected:
            edges.append((start, end, 1))
            for cut in range(start, end):
                occupancy[cut] += 1
        else:
            edges.append((end, start, -1))
    for cut, (used, limit) in enumerate(zip(occupancy, capacity, strict=True)):
        assert 0 <= used <= limit
        if used < limit:
            edges.append((cut, cut + 1, 0))
        if used:
            edges.append((cut + 1, cut, 0))
    distance = [0] * (len(capacity) + 1)
    for _ in distance:
        changed = False
        for start, end, cost in edges:
            value = distance[start] + cost
            if distance[end] > value:
                distance[end] = value
                changed = True
        if not changed:
            return occupancy
    raise AssertionError("a negative cycle improves the claimed residence schedule")


def model_trace(events, width, narrow, cap):
    """Small exhaustive control allowing encoding and deletion at every boundary."""
    storage = (0, width, narrow, width + narrow)

    def cut_options(states):
        new = {}
        for state, previous in states.items():
            for first, second in product(range(4), repeat=2):
                new_state = (first, second)
                if storage[first] + storage[second] > cap:
                    continue
                extra = 0
                for old, item in zip(state, new_state, strict=True):
                    if item & 1 and not old & 1:
                        break
                    if item & 2 and not old & 2:
                        if not old & 1:
                            break
                        extra += 1
                else:
                    new[new_state] = min(new.get(new_state, 10**9), previous + extra)
        return new

    state = cut_options({(1, 1): 0})
    for source, reduced in events:
        prepared = {}
        for old, cost in state.items():
            status = old[source]
            needed = 2 if reduced else 1
            updated = list(old)
            if not (status & needed):
                if not reduced or not status & 1:
                    continue
                updated[source] |= 2
                cost += 1
            key = tuple(updated)
            prepared[key] = min(prepared.get(key, 10**9), cost)
        state = cut_options(prepared)
    return min(state.values(), default=None)


def controls():
    checked = 0
    for flags in product((False, True), repeat=6):
        events = [(index % 2, flag) for index, flag in enumerate(flags)]
        baseline, intervals, calls, _ = reconstruct(events, "eager", 6, 2, 2)
        for capacity in range(2, 13):
            fallback = model_trace(events, 6, 2, capacity)
            if max(baseline) > capacity:
                assert fallback is None
            else:
                best = calls
                for active in product((0, 1), repeat=len(intervals)):
                    peak = max(value + 2 * sum(flag for flag, (start, end, _) in
                                               zip(active, intervals, strict=True)
                                               if start <= cut < end)
                               for cut, value in enumerate(baseline))
                    if peak <= capacity:
                        best = min(best, calls - sum(active))
                assert fallback == best
            checked += 1
    return checked


def validate(side, events, acquire, spec, narrow, caps):
    baseline, intervals, conversions, mixed = reconstruct(
        events, acquire, spec["wide_bytes"], narrow, 16
    )
    assert side["baseline"] == baseline and side["optional"] == intervals
    assert side["conversions"] == conversions and side["mixed"] == mixed
    assert side["narrow_uses"] == sum(narrow for _, narrow in events)
    assert [run["cap"] for run in side["runs"]] == caps
    for run in side["runs"]:
        selected = run["ids"]
        assert len(set(selected)) == len(selected) and all(0 <= i < len(intervals) for i in selected)
        limits = [(run["cap"] - value) // narrow for value in baseline]
        feasible_optimum(intervals, limits, selected)
        assert run["conversions"] == conversions - len(selected)
    return intervals


def aggregate(case, row, pair, cohorts, spec, witness):
    independent, owners = pair
    scope, order, acquire = row["scope"], row["order"], row["acquire"]
    a = trace(independent["choices"][scope]["safe"]["masks"], None, order)
    b = trace(None, owners["selected"][scope]["safe"]["mask"], order)
    narrow = case["bits"] * 32 + spec["scale_bytes"]
    distinct = row["policies"]
    floor = max(max(side["baseline"]) for side in distinct.values())
    caps = [floor + extra * narrow for extra in spec["common_peak_extra_narrow_records"]]
    for name, events in (("independent", a), ("shared", b)):
        validate(distinct[name], events, acquire, spec, narrow, caps)
    direct, shared = distinct["independent"], distinct["shared"]
    assert shared["mixed"] == 0 and not shared["optional"]
    gain = direct["narrow_uses"] - shared["narrow_uses"]
    assert gain >= 0
    totals = cohorts.setdefault(f"{order}/{acquire}", Counter())
    totals["settings"] += 1
    totals["independent_save_issues"] += gain
    totals["strict_issue_savings"] += gain > 0
    totals["larger_independent_minimum_peak"] += max(direct["baseline"]) > max(shared["baseline"])
    totals["extra_mixed_owners"] += direct["mixed"]
    for index, (left, right) in enumerate(zip(direct["runs"], shared["runs"], strict=True)):
        extra = left["conversions"] - right["conversions"]
        totals[f"extra_conversions/{index}"] += extra
        totals[f"matrix_gain_but_more_conversions/{index}"] += (gain > 0 and extra > 0)
        totals[f"matrix_gain_with_no_more_conversions/{index}"] += (gain > 0 and extra <= 0)
        totals[f"matrix_tie_but_more_conversions/{index}"] += (gain == 0 and extra > 0)
        if case["bits"] == 8 and scope == "relu/64":
            totals["int8_cases"] += index == 0
            totals[f"int8_independent_conversions/{index}"] += left["conversions"]
            totals[f"int8_shared_conversions/{index}"] += right["conversions"]
            totals[f"int8_independent_retained/{index}"] += len(left["ids"])
            totals[f"int8_shared_retained/{index}"] += len(right["ids"])
            if index == 0:
                totals["int8_independent_issues"] += 72 - direct["narrow_uses"]
                totals["int8_shared_issues"] += 72 - shared["narrow_uses"]
                totals["int8_largest_independent_peak"] = max(totals["int8_largest_independent_peak"],
                                                              max(direct["baseline"]))
                totals["int8_largest_shared_peak"] = max(totals["int8_largest_shared_peak"],
                                                         max(shared["baseline"]))
        if index == 0 and gain > 0 and extra > witness.get("extra", -1):
            witness.update(key=case["key"], family=case["family"], bits=case["bits"],
                           scope=scope, order=order, acquire=acquire, extra=extra, saved=gain,
                           independent_peak=max(direct["baseline"]), shared_peak=max(shared["baseline"]),
                           independent_calls=left["conversions"], shared_calls=right["conversions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    prior = json.loads(pinned(spec, "window_protocol").read_text())
    independent = unpack(spec, "window_evidence", spec["window_protocol_sha256"])
    owners = unpack(prior, "owner_evidence", prior["owner_protocol_sha256"])
    cohorts, witness = {}, {}
    for case, left, right in zip(report["cases"], independent, owners, strict=True):
        assert all(case[field] == left[field] == right[field] for field in ("key", "bits", "family", "path"))
        scopes = set(product(left["choices"], spec["copy_orders"], spec["source_acquisition"]))
        assert len(case["rows"]) == len(scopes)
        for row in case["rows"]:
            scopes.remove((row["scope"], row["order"], row["acquire"]))
            aggregate(case, row, (left, right), cohorts, spec, witness)
        assert not scopes
    audit = dict(cases=len(independent), exhaustive_state_controls=controls(),
                 cohorts=cohorts, witness=witness)
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
