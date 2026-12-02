"""Conditional same-count controls for errors measured on frozen regions.

Each stratum retains its chosen-region count. If per-region dense work is
constant within a stratum, that work is matched. Sparse executed work and
hardware costs need separate checks. The best same-count assignment uses true
errors only as an offline bound; it is never a deployable selector.
"""

import numpy as np


def matched_choices(baseline, candidate, selected, offsets, *, trials=4096, seed=7458):
    """Return exact conditional moments, saved random draws and stratum details.

    ``baseline`` and ``candidate`` are nonnegative region-error energies in the
    same output space; ``selected`` chooses the candidate. ``offsets`` splits
    their common order into nonempty strata. In a stratum with n regions and k
    choices, random controls uniformly choose k distinct regions. For error
    increments d, E[sum d] = k*mean(d) and Var[sum d] =
    k*(n-k)/(n*(n-1))*sum((d-mean(d))**2), with variance zero for n=1.
    These moments describe conditional assignments of these saved regions.
    Monte Carlo tail counts are neither population p-values nor quality metrics.
    """
    baseline, candidate = np.asarray(baseline), np.asarray(candidate)
    selected, offsets = np.asarray(selected), np.asarray(offsets)
    if (
        baseline.ndim != 1
        or not len(baseline)
        or candidate.shape != baseline.shape
        or baseline.dtype.kind not in "fi"
        or candidate.dtype.kind not in "fi"
        or selected.dtype != np.bool_
        or selected.shape != baseline.shape
        or offsets.ndim != 1
        or offsets.dtype.kind not in "iu"
        or len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != len(baseline)
        or any(int(a) >= int(b) for a, b in zip(offsets[:-1], offsets[1:]))
        or type(trials) is not int
        or trials < 1
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError(
            "matching energies, boolean choices and complete strata required"
        )
    baseline, candidate = baseline.astype(np.float64), candidate.astype(np.float64)
    if (
        not np.isfinite(baseline).all()
        or not np.isfinite(candidate).all()
        or (baseline < 0).any()
        or (candidate < 0).any()
    ):
        raise ValueError("finite nonnegative error energies required")
    rng = np.random.default_rng(seed)
    base_sse = float(baseline.sum())
    expectation, oracle, variance = base_sse, base_sse, 0.0
    draws = np.full(trials, base_sse)
    strata = []
    for first, last in zip(offsets[:-1], offsets[1:]):
        first, last = int(first), int(last)
        mask = selected[first:last]
        delta = candidate[first:last] - baseline[first:last]
        n, k = len(delta), int(mask.sum())
        mean = float(k * delta.mean())
        var = (
            float(k * (n - k) / (n * (n - 1)) * np.square(delta - delta.mean()).sum())
            if n > 1
            else 0.0
        )
        best = float(np.sort(delta)[:k].sum())
        expectation += mean
        variance += var
        oracle += best
        if k == n:
            draws += delta.sum()
        elif k:
            indices = np.argpartition(rng.random((trials, n)), k - 1, axis=1)[:, :k]
            draws += delta[indices].sum(1)
        strata.append(
            dict(
                first=first,
                last=last,
                regions=n,
                selected=k,
                actual_sse_delta=float(delta[mask].sum()),
                expected_sse_delta=mean,
                sse_variance=var,
                best_same_count_sse_delta=best,
            )
        )
    actual = float(np.where(selected, candidate, baseline).sum())
    summary = dict(
        actual_sse=actual,
        matched_expected_sse=expectation,
        matched_sse_variance=variance,
        best_same_count_sse=oracle,
        sse_advantage_over_matched_expectation=expectation - actual,
        monte_carlo_sse_mean=float(draws.mean()),
        monte_carlo_at_least_as_good_count=int(np.count_nonzero(draws <= actual)),
        trials=trials,
        seed=seed,
    )
    if not np.isfinite(draws).all() or not all(
        np.isfinite(v) for v in summary.values()
    ):
        raise ValueError("error energies overflowed conditional statistics")
    return summary, draws, strata
