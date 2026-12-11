"""Offline information/certificate diagnostics on existing finite-law arrays.

True output norms, exact means, bias outputs and error energies are research
oracles. FP64 spectral estimates and these calculations are not hardware
certificates or proposed free online observations.
"""

import numpy as np


NUMERIC_RTOL = 1e-10


def moment_metrics(arrays, gamma, group_sizes):
    """Separate law MSE, a triangle-family floor and fixed-metadata controls."""
    if not np.isfinite(gamma) or gamma < 0 or np.any(group_sizes <= 0):
        raise ValueError("A finite operator coefficient and valid group sizes are required")
    mean = arrays["exact_mean"].sum(axis=-1)
    coarse = arrays["group_mean"].sum(axis=-1)
    bias = arrays["bias_output_squared"]
    maximum = arrays["group_maximum"].max(axis=-1)
    fourth = arrays["fourth_upper"].sum(axis=-1)
    positive = gamma * maximum * coarse
    old_variance = 2 * positive + fourth
    trace_variance = 2 * np.minimum(positive, coarse**2) + fourth
    credit_ceiling = 6 * (arrays["group_mean"]**2 / group_sizes).sum(axis=-1)
    credit_raw = trace_variance - credit_ceiling
    # This is an optimistic LOWER floor for the credit-only family, never a
    # claimed safe upper variance. Preserve raw negatives for diagnostics.
    credit_floor = np.maximum(credit_raw, 0)
    return {
        "exact_mean": mean,
        "coarse_mean": coarse,
        "output_bias_squared": bias,
        "conditional_mse": mean + bias,
        "triangle_floor_squared": (np.sqrt(mean) + np.sqrt(bias))**2,
        "old_variance": old_variance,
        "trace_variance": trace_variance,
        "credit_ceiling": credit_ceiling,
        "credit_raw": credit_raw,
        "credit_optimistic_variance_floor": credit_floor,
        "bias_cap_squared": gamma * arrays["bias_cap"].sum(axis=-1),
        "measured_bias_squared": gamma * arrays["measured_bias"].sum(axis=-1),
    }


def radius_squared(mean, variance, bias_squared, alpha):
    """Evaluate one declared triangle--Cantelli radius without threshold slack."""
    if not 0 < alpha < 1:
        raise ValueError("Risk must be strictly between zero and one")
    if any(np.any(value < 0) for value in (mean, variance, bias_squared)):
        raise ValueError("Nonnegative moment/radius inputs are required")
    result = (
        np.sqrt(bias_squared)
        + np.sqrt(mean + np.sqrt(variance * (1 - alpha) / alpha))
    )**2
    if not np.isfinite(result).all():
        raise ValueError("The numerical radius overflowed or became nonfinite")
    return result


def within_budgets(energy, reference_squared, budgets):
    """Keep zero-reference cases; compare squared values with no added slack."""
    return np.stack([
        energy <= epsilon**2 * reference_squared for epsilon in budgets
    ])


def spectral_intervals(gram, reduction, residual_squared, actual_error_squared):
    """Bracket the ideal TOP-eigenvector guard, not arbitrary linear observers.

    This corpus has K>N, so the input Gram has an exact nullspace. Numerical
    eigenvalues are recorded before any explicitly reported diagnostic flooring.
    No rigorous eigenvalue enclosure or native-arithmetic claim follows.
    """
    outputs = len(gram)
    if gram.shape != (outputs, outputs) or reduction <= outputs:
        raise ValueError("A square Gram with a wider logical input is required")
    if residual_squared.shape != actual_error_squared.shape:
        raise ValueError("Residual/output-energy shapes disagree")
    if np.any(residual_squared < 0) or np.any(actual_error_squared < 0):
        raise ValueError("Squared energies must be nonnegative")
    eigenvalues = np.linalg.eigvalsh(gram)[::-1]
    scale = max(float(np.max(np.abs(eigenvalues))), np.finfo(np.float64).tiny)
    tolerance = NUMERIC_RTOL * scale
    if np.any(eigenvalues < -tolerance):
        raise ValueError("The saved Gram has a materially negative computed eigenvalue")
    used = np.maximum(eigenvalues, 0)
    tail = np.concatenate((used, [0.0]))
    largest = float(used[0])
    e, d = residual_squared, actual_error_squared
    if largest == 0:
        if np.any(d != 0):
            raise ValueError("Zero Gram spectrum disagrees with nonzero output error")
        lower = np.zeros((outputs + 1, *d.shape))
        upper = lower.copy()
        excess = np.zeros_like(d)
    else:
        bound = largest * e
        excess = d - bound
        allowed = NUMERIC_RTOL * np.maximum.reduce(
            (d, bound, np.full_like(d, np.finfo(np.float64).tiny))
        )
        if np.any(excess > allowed):
            raise ValueError("Saved output error exceeds the numerical global norm envelope")
        lower = np.maximum(d[None], tail[:, None, None] * e[None])
        upper = d[None] + tail[:, None, None] * (e - d / largest)[None]
        lower[0] = upper[0] = bound
        lower[-1] = upper[-1] = d
    return {
        "eigenvalues_raw": eigenvalues,
        "eigenvalues_used": used,
        "lower": lower,
        "upper": upper,
        "diagnostics": {
            "eigenvalue_tolerance": tolerance,
            "negative_eigenvalues": int((eigenvalues < 0).sum()),
            "near_zero_eigenvalues": int((np.abs(eigenvalues) <= tolerance).sum()),
            "diagnostic_negative_flooring": bool((eigenvalues < 0).any()),
            "gram_asymmetry_max_abs": float(np.max(np.abs(gram - gram.T))),
            "positive_D_minus_bE_count": int((excess > 0).sum()),
            "positive_D_minus_bE_max": float(np.maximum(excess, 0).max(initial=0)),
            "numerical_not_certified": True,
        },
    }
