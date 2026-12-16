"""Check size-admission thresholds by reconstructing and replaying both boundaries."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_receiver_last_use_capacity import brute_write_actions, frozen_rows, possible_orders, resident_peak
from receiver_last_use_capacity import Allocation
from receiver_size_threshold import prefix_transitions, size_threshold

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/receiver-size-threshold-20261216/protocol.json"


def fit_at_width(orders, sizes, initial, allocation, shared, row, panel, size, capacity):
    changed_sizes = [list(values) for values in sizes]
    changed_initial = [list(values) for values in initial]
    changed_sizes[row][panel] = size
    changed_initial[row][panel] = size
    return any(resident_peak(order, changed_sizes, changed_initial, allocation, shared) <= capacity
               for order in orders)


def summarize_case(raw, case, spec, orders):
    profile, preloads, allocation, offset = case["config"]
    shared = spec["shared_panels"]
    initial = [[size if panel < count else 0 for panel, size in enumerate(row)]
               for row, count in zip(raw, preloads, strict=True)]
    upper = [[value or 256 for value in row] for row in initial]
    occupancy = sum(map(sum, initial))
    base = min(resident_peak(order, upper, initial, allocation, shared) for order in orders)
    capacity = base + offset
    assert (case["capacity"], case["before"]) == (capacity, occupancy)
    assert len(case["choices"]) == len(raw)
    for row, (payload, limit, *staged) in enumerate(case["choices"]):
        panel = preloads[row]
        assert payload == raw[row][panel]
        assert -1 <= limit <= 256
        if limit >= 0:
            assert fit_at_width(orders, upper, initial, allocation, shared, row, panel, limit, capacity)
        if limit < 256:
            assert not fit_at_width(orders, upper, initial, allocation, shared, row, panel, limit + 1, capacity)
        assert len(staged) == len(spec["scratch_bytes"])
        for bound, scratch in zip(staged, spec["scratch_bytes"], strict=True):
            if bound >= 0:
                assert occupancy + scratch + bound <= capacity
                assert fit_at_width(orders, upper, initial, allocation, shared, row, panel, bound, capacity)
            if bound < 256 and occupancy + scratch + bound + 1 <= capacity:
                assert not fit_at_width(orders, upper, initial, allocation, shared, row, panel, bound + 1, capacity)
        yield dict(profile=profile, preloads=preloads, allocation=allocation, offset=offset,
                   row=row, panel=panel, payload=payload, limit=limit, staged=staged,
                   capacity=capacity, before=occupancy)


def generic_controls():
    """Compare every threshold to arbitrary byte writes and releases on small graphs."""
    checks = 0
    for deps, sizes, target in product(((0, 0, 0), (0, 1, 2), (0, 0, 2)),
                                       product(range(2), repeat=6), range(3)):
        readers = (5, 3, 6)
        allocations = [Allocation(sizes[2*i], 1+sizes[2*i+1], readers[i])
                       for i in range(3)]
        initial = sum(item.stored for item in allocations)
        original = allocations[target]
        graph, terminal = prefix_transitions(deps, allocations, target)
        widths = range(original.remaining + 1)
        tested = [brute_write_actions(deps, allocations[:target] + [
            Allocation(original.stored+w, 0, original.readers)
        ] + allocations[target+1:]) for w in widths]
        for capacity in range(sum(item.stored+item.remaining for item in allocations)+1):
            bound = max((w for w in widths if tested[w] <= capacity), default=-1)
            assert size_threshold(initial, graph, terminal, original.remaining, capacity) == bound
            checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    stats = defaultdict(lambda: dict(cases=0, wide=0, exact_only=0, staged_256_only=0, staged_512_only=0))
    witnesses = {}
    settings = 0
    order_sets = {profile: list(possible_orders(spec["rows_per_case"], profile))
                  for profile in spec["branch_orders"]}
    expected = {(profile, tuple(preload), allocation, offset)
                for profile, preload, allocation, offset in product(
                    spec["branch_orders"], spec["preload_layouts"], spec["allocations"], spec["capacity_offsets"])}
    for group, cohort in zip(frozen_rows(spec), report["cohorts"], strict=True):
        assert cohort["keys"] == [row["labels"] for row in group] and cohort["fixture"] == group[0]["fixture"]
        raw = [[(65, 129, 256)[code] for code in row["policies"]["32"]["prefix"]["choices"]] for row in group]
        observed = set()
        for case in cohort["cases"]:
            profile, preload, allocation, offset = case["config"]
            config = (profile, tuple(preload), allocation, offset)
            assert config not in observed
            observed.add(config)
            settings += 1
            for record in summarize_case(raw, case, spec, order_sets[profile]):
                payload = record["payload"]
                limit = record["limit"]
                staged_256, staged_512 = record["staged"]
                stat = stats[f"{profile}/{offset}"]
                stat["cases"] += 1
                stat["wide"] += limit == 256
                if limit < 256 and payload <= limit:
                    stat["exact_only"] += 1
                    stat["staged_256_only"] += payload <= staged_256
                    stat["staged_512_only"] += payload <= staged_512
                    witness = dict(record, keys=cohort["keys"], fixture=cohort["fixture"])
                    if payload > staged_512:
                        witnesses.setdefault("blocked_by_scratch", witness)
                    if payload <= staged_512:
                        witnesses.setdefault("fits_paid_staging", witness)
                    if offset >= 0:
                        witnesses.setdefault("safe_start", witness)
        assert observed == expected
    controls = generic_controls()
    result = dict(settings=settings, cohorts=len(report["cohorts"]), totals=dict(stats),
                  witnesses=witnesses, exhaustive_controls=controls)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
