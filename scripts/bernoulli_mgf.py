"""Numerical scalar envelopes for a declared independent finite-rounding law.

Kearns--Saul and the Hsu--Kakade--Zhang bound are existing theory. Coefficients
and receiver metadata here are FP64 diagnostics, not finite hardware proofs.
Four-wise independence alone does not supply the required joint MGF contract.
"""

import numpy as np


DENOMINATOR = 256
METHODS = ("hoeffding", "ratio", "hull")
RTOL = 1e-10


def law_table():
    """Return scalar variance, optimal two-sided proxy and upper hull indices."""
    probability = np.arange(DENOMINATOR // 2 + 1, dtype=np.float64) / DENOMINATOR
    variance = probability * (1 - probability)
    proxy = np.zeros_like(variance)
    interior = probability[1:-1]
    proxy[1:-1] = (1 - 2 * interior) / (2 * (np.log1p(-interior) - np.log(interior)))
    proxy[-1] = 0.25
    hull = []
    for index in range(len(variance)):
        while len(hull) >= 2:
            first, second = hull[-2:]
            cross = ((proxy[second] - proxy[first]) * (variance[index] - variance[second])
                     - (proxy[index] - proxy[second]) * (variance[second] - variance[first]))
            if cross > 0:
                break
            hull.pop()
        hull.append(index)
    return variance, proxy, np.array(hull, dtype=np.int64)


def grouped_proxies(arrays, group_sizes):
    """Use saved sum/max variance, group scale and receiver-column maximum.

    The hull is a source-law table, independent of weights or network identity.
    Jensen applies to its concave envelope; analytic concavity of the original
    probability-dependent formula is not assumed. No individual counts are read.
    """
    variance, proxy, hull = law_table()
    total = arrays["group_variance"]
    maximum = arrays["group_maximum"]
    scale_squared = np.exp2(2 * arrays["exponents"])
    if not np.isfinite(scale_squared).all() or np.any(scale_squared <= 0):
        raise ValueError("Finite positive squared group scales are required")
    if group_sizes.shape != total.shape[-1:] or np.any(group_sizes <= 0):
        raise ValueError("Actual valid group lengths are required")
    normalized = total / scale_squared
    normalized_maximum = maximum / scale_squared
    if (np.any(normalized < 0) or np.any(normalized > group_sizes * normalized_maximum)
            or np.any(normalized_maximum > 0.25)):
        raise ValueError("The saved group variance summaries are inconsistent")
    indices = np.searchsorted(variance, normalized_maximum, side="right") - 1
    if np.any(indices < 0) or not np.array_equal(variance[indices], normalized_maximum):
        raise ValueError("The maximum variance is not on the original finite probability grid")
    mean = arrays["group_mean"]
    if np.any((total == 0) & (mean != 0)):
        raise ValueError("A zero-variance group has a nonzero saved mean envelope")
    weight_maximum = np.divide(mean, total, out=np.zeros_like(mean), where=total > 0)
    hull_sum = scale_squared * group_sizes * np.interp(
        normalized / group_sizes, variance[hull], proxy[hull]
    )
    ratio = float(np.max(proxy[1:] / variance[1:]))
    active = total > 0
    source_maximum = scale_squared * np.maximum.accumulate(proxy)[indices]
    range_maximum = np.where(active, scale_squared / 4, 0)
    return {
        "hoeffding": {
            "mean": (weight_maximum * range_maximum * group_sizes).sum(axis=-1),
            "maximum": range_maximum.max(axis=-1),
        },
        "ratio": {"mean": ratio * mean.sum(axis=-1),
                  "maximum": source_maximum.max(axis=-1)},
        "hull": {"mean": (weight_maximum * hull_sum).sum(axis=-1),
                 "maximum": source_maximum.max(axis=-1)},
    }


def receiver_profile(source, gamma):
    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError("A finite nonnegative receiver coefficient is required")
    mean = source["mean"]
    operator = gamma * source["maximum"]
    return {"mean": mean, "operator": operator,
            "squared_trace": np.minimum(operator * mean, mean**2)}


def cohort_profile(profile):
    """Concatenated rows require the DECLARED independent-row joint MGF law."""
    return {"mean": profile["mean"].sum(axis=-1),
            "operator": profile["operator"].max(axis=-1),
            "squared_trace": profile["squared_trace"].sum(axis=-1)}


def radius_squared(profile, bias_squared, alpha):
    if not 0 < alpha < 1:
        raise ValueError("Risk must be strictly between zero and one")
    values = (*profile.values(), bias_squared)
    if any(not np.isfinite(value).all() or np.any(value < 0) for value in values):
        raise ValueError("Finite nonnegative proxy values are required")
    tail = -np.log(alpha)
    centered = (profile["mean"] + 2 * np.sqrt(profile["squared_trace"] * tail)
                + 2 * profile["operator"] * tail)
    return (np.sqrt(bias_squared) + np.sqrt(centered))**2
