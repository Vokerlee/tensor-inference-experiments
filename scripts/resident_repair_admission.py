"""Use completed base partials to bound a repair before its extra issue."""

from itertools import combinations
from math import sqrt

import numpy as np

from paired_activation_metric import prepare
from ray_aligned_source import normalized_radius


def spectral_menu(weights, spans):
    """Bounds for every subset of the three fixed K256 fragments."""
    assert len(spans) == 3
    result = {}
    for size in (1, 2, 3):
        for selected in combinations(range(len(spans)), size):
            packed = np.concatenate([weights[:, spans[i][0]:spans[i][1]] for i in selected], axis=1)
            result[selected] = prepare(packed, ()).spectral_upper
    return result


def radius(energy, spectral):
    """Choose the best way to split a residual into spectral terms."""
    values = np.sqrt(np.maximum(0., energy))
    bounds = [sqrt(spectral[0, 1, 2] * float(np.sum(energy)))]
    for first in range(3):
        others = tuple(i for i in range(3) if i != first)
        bounds.append(sqrt(spectral[first,] * energy[first])
                      + sqrt(spectral[others] * sum(energy[index] for index in others)))
    bounds.append(sum(sqrt(spectral[i,]) * value for i, value in enumerate(values)))
    return float(min(bounds))


def project(vector, codes):
    coefficient = float(vector @ codes) / float(codes @ codes) if np.any(codes) else 0.
    remainder = vector - coefficient * codes
    return coefficient, remainder, float(remainder @ remainder)


def predict(spans, spectral, initial, codes, repair, partials, base, selected, epsilon):
    residual = initial - codes - repair
    masses = [float(residual[lo:hi] @ residual[lo:hi]) for lo, hi in spans]
    bound = radius(masses, spectral)
    lo, hi = spans[selected]
    encoded = repair[lo:hi]
    maximum = sqrt(spectral[selected,] * float(encoded @ encoded))
    native_norm = float(np.linalg.norm(base))
    norm_low = max(0., native_norm - maximum)
    ordinary = normalized_radius(norm_low**2, bound, 1., len(base), epsilon)

    gain, _, unseen = project(encoded, codes[lo:hi])
    center = base + gain * partials[selected]
    unobserved = sqrt(spectral[selected,] * unseen)
    explained_lower = max(norm_low, float(np.linalg.norm(center)) - unobserved)
    projected = [project(residual[a:b], codes[a:b]) for a, b in spans]
    deterministic = sum(coefficient * part
                        for (coefficient, _, _), part in zip(projected, partials, strict=True))
    unexplained = radius([item[2] for item in projected], spectral)
    joint = min(bound, float(np.linalg.norm(deterministic)) + unexplained)
    with_partials = normalized_radius(explained_lower**2, joint, 1., len(base), epsilon)
    return dict(cone=ordinary, partials=with_partials, norm_low=norm_low,
                explained_norm_low=explained_lower, radius=bound, explained_radius=joint,
                source_parts=[item[1] for item in projected], center=deterministic)
