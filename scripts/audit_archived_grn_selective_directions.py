"""Verify early decisions by enumerating every affordable row subset."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations
import json
from math import ceil
from pathlib import Path

from archived_grn_selective_directions import PARENT, PROTOCOL, load_reports


def max_count(costs, allowance):
    return max(size for size in range(len(costs) + 1)
               if any(sum(subset) <= allowance for subset in combinations(costs, size)))


def replay(strategy, record, rows, caps, tails, frame, allowance):
    max_rank = caps[-1]
    final = [row["int16_frame"][str(max_rank)] for row in rows]
    upper = [row["int16_frame"]["0"] for row in rows]
    acquired = [0 for _ in rows]

    def lower_bound(i):
        energy = rows[i]["energy"]
        spent = acquired[i]
        missing = Fraction((tails[spent] - tails[max_rank]) * energy, frame)
        asymptote = Fraction(tails[max_rank] * energy, frame)
        return max(ceil(asymptote), upper[i] - ceil(missing))

    lower = [lower_bound(index) for index in range(len(rows))]
    optimum = max_count(final, allowance)
    for low, exact, high in zip(lower, final, upper, strict=True):
        assert low <= exact <= high
    initially_resolved = max_count(lower, allowance) == max_count(upper, allowance)
    if strategy == "zero_rank_screen":
        expected = [] if initially_resolved else [(i, max_rank) for i in range(len(rows))]
        assert [(i, rank) for i, rank, _, _ in record["trace"]] == expected
    for index, rank, recorded_lower, recorded_upper in record["trace"]:
        if strategy == "certificate_guided":
            optimistic = max_count(lower, allowance)
            assert max_count(upper, allowance) < optimistic
            least_cost = sorted(range(len(rows)), key=lambda i: (lower[i], i))[:optimistic]
            candidates = [i for i in least_cost if acquired[i] < max_rank]
            chosen = sorted(candidates, key=lambda i: (lower[i], acquired[i], i))[0]
            assert index == chosen and rank == caps[caps.index(acquired[index]) + 1]
        assert acquired[index] < rank <= max_rank
        acquired[index] = rank
        upper[index] = rows[index]["int16_frame"][str(rank)]
        lower[index] = max(lower[index], lower_bound(index))
        assert lower[index] == recorded_lower and upper[index] == recorded_upper
        assert lower[index] <= final[index] <= upper[index]
    chosen = record["chosen"]
    assert len(set(chosen)) == len(chosen) == optimum
    assert all(0 <= index < len(rows) for index in chosen)
    assert sum(upper[index] for index in chosen) <= allowance
    assert max_count(lower, allowance) == max_count(upper, allowance) == optimum
    assert record["queries"] == sum(acquired) <= max_rank * len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    parent = json.loads(PARENT.read_bytes())
    result = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert result["protocol_sha256"] == sha256(raw).hexdigest()
    reports = load_reports()
    indices = []
    layers = {}
    for original, spectral, directional in zip(*(reports[name]["layers"] for name in ("exact", "spectral", "directions")), strict=True):
        layers[directional["block"]] = (original, spectral, directional)
        for cohort in parent["spatial_cohorts"]:
            for scale in protocol["scale_controls"]:
                for k in parent["tolerance_divisors"]:
                    for rank in protocol["ranks"][1:]:
                        indices.append((directional["block"], cohort, scale, k, rank))
    totals = Counter()
    for case, (block, positions, scale, k, rank) in zip(result["cases"], indices, strict=True):
        assert (case["block"], case["positions"], case["scale"], case["k"], case["rank"]) == (block, positions, scale, k, rank)
        original, spectral, directional = layers[block]
        start = sum(len(cohort) for cohort in parent["spatial_cohorts"][:parent["spatial_cohorts"].index(positions)])
        selected = slice(start, start + len(positions))
        rows = directional["rows"][selected]
        scale_value = (sum(row["reference"] for row in original["rows"][selected]) if scale == "exact" else
                       sum(row["lower_reference"]["1"] for row in spectral["rows"][selected]))
        budget = scale_value // k**2
        prepared = directional["descriptor"]
        tails = [*prepared["major"], 0]
        ranks = [cap for cap in protocol["ranks"] if cap <= rank]
        expected = max_count([row["int16_frame"][str(rank)] for row in rows], budget)
        assert expected == case["savings"]
        label = f"{scale}/{k}/{rank}"
        totals[label + "/savings"] += expected
        totals[label + "/fixed_rank"] += len(rows) * rank
        assert set(case["policies"]) == set(protocol["policies"][1:])
        for strategy, record in case["policies"].items():
            replay(strategy, record, rows, ranks, tails, prepared["frame_lower"], budget)
            totals[f"{label}/{strategy}"] += record["queries"]
    assert result["totals"] == totals
    counts = {"cohort_controls": len(indices), "selective_policies": 2 * len(indices)}
    (target / "audit.json").write_text(json.dumps({"counts": counts, "totals": totals}, indent=2, sort_keys=True) + "\n")
    print(json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
