"""Exhaustively check finite feeder contracts with a per-tick state oracle."""

import argparse
import gzip
from itertools import combinations_with_replacement, product
import json
from pathlib import Path

from audit_retention_read_lower_bound import study as interval_controls
from conv_register_read_tradeoff import burst_comparison, compare
from window_read_retention import (
    Word, enumerate_register_states, latest_schedule, occupancy,
    partition_frontier, reload_bound,
)


def controls():
    time = 6
    seeds = (
        (0, 6, (1, 4)), (0, 6, (2, 4, 6)), (1, 6, (3, 5)),
        (0, 3, (2, 4)), (1, 4, (4, 5)), (2, 5, (3, 6)),
        (1, 5, (4,)), (3, 5, (6,)), (0, 5, (2, 3, 5)),
        (0, 4, (4, 6)), (1, 4, (2, 4, 5)), (0, 6, (1, 2, 5)),
    )
    ports = ((0, 1, 2, 3, 4, 5), (0, 2, 4, 5), (0, 1, 3, 5), (1, 2, 3, 4))
    checked = feasible = improved = loose = 0
    witnesses = {}
    for batch, banks, pattern in product(combinations_with_replacement(seeds, 3), ((0, 0, 0), (0, 0, 1)), ports):
        words = tuple(Word(bank, ready, expiry, uses)
                      for bank, (ready, expiry, uses) in zip(banks, batch, strict=True))
        slots = (pattern, tuple(range(time))) if max(banks) else (pattern,)
        actual = partition_frontier(words, slots)
        reference = [enumerate_register_states(words, slots, capacity) for capacity in range(4)]
        assert actual == reference, (words, slots, actual, reference)
        checked += len(actual)
        lower = [reload_bound(words, slots, cut) for cut in range(time + 1)]
        if actual[-1] is None:
            continue
        feasible += 1
        need = next(index for index, count in enumerate(actual) if count is not None)
        assert need >= max(lower), (words, slots, actual, lower)
        one = latest_schedule(words, slots, ((), (), ()))
        assert one is not None
        original = max(occupancy(one, time))
        record = dict(words=[vars(word) for word in words], slots=slots, frontier=actual,
                      pointwise_lower=lower, one_read_peak=original)
        if original > need:
            improved += 1
            witnesses.setdefault("reread", record)
        if need > max(lower):
            loose += 1
            witnesses.setdefault("cut_gap", record)
    assert "reread" in witnesses
    return dict(checked=checked, feasible=feasible, improved=improved, loose=loose, witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    results = controls()
    target.mkdir(parents=True, exist_ok=False)
    (target / "report.json.gz").write_bytes(gzip.compress(
        json.dumps({"controls": results, "feeder": compare(),
                    "multi_cut": interval_controls(), "burst": burst_comparison()}, allow_nan=False).encode(), mtime=0))
    print({key: value for key, value in results.items() if key != "witnesses"}, flush=True)


if __name__ == "__main__":
    main()
