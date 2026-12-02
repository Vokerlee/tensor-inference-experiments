"""Independent pairwise-difference moments and sorted-key draw replay.

Does not import the producer's routing, aggregation or statistics functions.
It evaluates already saved error labels, not receiving products or energy.
"""

from itertools import combinations
import math

import numpy as np

from array_evidence_audit import audit_fields
from paired_observer_policy_audit import match_fields


def audit_statistics(baseline, candidate, take, offsets, saved, draws):
    trials, seed = saved["trials"], saved["seed"]
    if (
        draws.dtype != np.float64
        or draws.shape != (trials,)
        or not np.isfinite(draws).all()
    ):
        raise ValueError("complete finite FP64 conditional draws required")
    rng = np.random.default_rng(seed)
    base_sse = math.fsum(baseline)
    replay = np.full(trials, base_sse)
    expectation, oracle, variance = base_sse, base_sse, 0.0
    if len(saved["strata"]) != len(offsets) - 1:
        raise ValueError("complete conditional strata required")
    for first, last, row in zip(offsets[:-1], offsets[1:], saved["strata"]):
        first, last = int(first), int(last)
        delta = candidate[first:last] - baseline[first:last]
        mask = take[first:last]
        n, k = len(delta), int(mask.sum())
        probability = k / n
        mean = probability * math.fsum(delta)
        if k in (0, n):
            var = 0.0
        else:
            squared_gaps = math.fsum(
                (float(a) - float(b)) ** 2 for a, b in combinations(delta, 2)
            )
            var = k * (n - k) / (n * n * (n - 1)) * squared_gaps
        best = math.fsum(sorted(delta)[:k])
        match_fields(
            row,
            dict(first=first, last=last, regions=n, selected=k),
            "conditional stratum count differs",
        )
        audit_fields(
            dict(
                actual_sse_delta=math.fsum(delta[mask]),
                expected_sse_delta=mean,
                sse_variance=var,
                best_same_count_sse_delta=best,
            ),
            row,
        )
        expectation += mean
        variance += var
        oracle += best
        if k == n:
            replay += math.fsum(delta)
        elif k:
            # Independently sort all keys instead of the producer's partial partition.
            indices = np.argsort(rng.random((trials, n)), axis=1)[:, :k]
            replay += delta[indices].sum(1)
    if not np.allclose(replay, draws, rtol=2e-13, atol=1e-10):
        raise ValueError("saved random errors differ from same-count assignment replay")
    actual = math.fsum(np.where(take, candidate, baseline))
    expected = dict(
        actual_sse=actual,
        matched_expected_sse=expectation,
        matched_sse_variance=variance,
        best_same_count_sse=oracle,
        monte_carlo_sse_mean=float(draws.mean()),
    )
    audit_fields(expected, saved)
    # A difference between two large sums needs an absolute forward-error
    # allowance at zero, even when both sums separately agree to FP64 precision.
    operations = 2 * len(baseline) + 3 * len(offsets) + 6
    unit = np.finfo(np.float64).eps / 2
    gamma = operations * unit / (1 - operations * unit)
    scale = (
        math.fsum(baseline)
        + math.fsum(candidate)
        + math.fsum(np.abs(candidate - baseline))
    )
    allowance = gamma * scale
    gain = expectation - actual
    if abs(saved["sse_advantage_over_matched_expectation"] - gain) > allowance:
        raise ValueError("conditional gain exceeds FP64 summation allowance")
    expected.update(
        sse_advantage_over_matched_expectation=gain, gain_roundoff_allowance=allowance
    )
    # The producer's recorded threshold is audited above; use it for the exact
    # empirical count, avoiding a different FP64 sum tree at an equality boundary.
    count = int(np.count_nonzero(draws <= saved["actual_sse"]))
    match_fields(
        saved,
        dict(monte_carlo_at_least_as_good_count=count),
        "empirical conditional tail count differs",
    )
    return {**expected, "monte_carlo_at_least_as_good_count": count}


def audit_common_energy(plane, inverse, regions, subtiles, saved):
    if (
        plane.dtype != np.float32
        or plane.shape != (len(inverse), regions * subtiles)
        or saved.dtype != np.float32
        or saved.shape != (regions,)
        or subtiles not in (1, 4)
        or not np.isfinite(plane).all()
        or not np.isfinite(saved).all()
        or not np.isfinite(inverse).all()
        or (plane < 0).any()
        or (inverse < 0).any()
    ):
        raise ValueError("finite nonnegative matching observer aggregation required")
    # The producer rounds inverse coefficients to FP32 before multiplication.
    weighted = (
        plane.astype(np.float64)
        * inverse.astype(np.float32).astype(np.float64)[:, None]
    )
    reference = weighted.sum(0).reshape(subtiles, regions).sum(0)
    operations = len(inverse) + subtiles + 1
    unit = np.finfo(np.float32).eps / 2
    gamma = operations * unit / (1 - operations * unit)
    bound = gamma * reference + operations * float(
        np.nextafter(np.float32(0), np.float32(1))
    )
    if not (np.abs(saved.astype(np.float64) - reference) <= bound).all():
        raise ValueError("saved observer aggregation exceeds FP32 forward-error bound")
