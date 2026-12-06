"""Finite-reference error components and their interference, per saved region.

This standard additive identity is diagnostic, not a runtime estimator or new
theorem. Persistent error includes everything present in the supplied baseline;
its causes cannot be separated by naming it weight error.
"""

import numpy as np


def components(reference, baseline, activation, actual):
    arrays = [
        np.asarray(x, dtype=np.float64)
        for x in (reference, baseline, activation, actual)
    ]
    if (
        arrays[0].ndim != 4
        or min(arrays[0].shape) < 1
        or any(x.shape != arrays[0].shape or not np.isfinite(x).all() for x in arrays)
    ):
        raise ValueError("matching finite region/channel/height/width arrays required")
    reference, baseline, activation, actual = arrays
    persistent = baseline - reference
    ideal = baseline + activation
    rounding = actual - ideal
    observed = actual - reference

    def flatten(value):
        return value.reshape(value.shape[0], -1)

    def energy(value):
        return np.square(flatten(value)).sum(axis=-1)

    def cross(left, right):
        return 2 * np.sum(flatten(left) * flatten(right), axis=-1)

    stats = dict(
        persistent_squared=energy(persistent),
        activation_squared=energy(activation),
        rounding_squared=energy(rounding),
        persistent_activation_cross=cross(persistent, activation),
        persistent_rounding_cross=cross(persistent, rounding),
        activation_rounding_cross=cross(activation, rounding),
        ideal_error_squared=energy(ideal - reference),
        observed_error_squared=energy(observed),
        reference_squared=energy(reference),
        closure_maximum_absolute=np.max(
            np.abs(flatten(observed - (persistent + activation + rounding))), axis=-1
        ),
    )
    norm_sum = (
        stats["persistent_squared"]
        + stats["activation_squared"]
        + stats["rounding_squared"]
    )
    reconstructed = (
        norm_sum
        + stats["persistent_activation_cross"]
        + stats["persistent_rounding_cross"]
        + stats["activation_rounding_cross"]
    )
    tolerance = 2e-12 * np.maximum(1, norm_sum)
    if np.any(np.abs(reconstructed - stats["observed_error_squared"]) > tolerance):
        raise ArithmeticError("finite-reference squared-error closure failed")
    return stats
