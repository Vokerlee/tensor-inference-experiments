"""Fit packet gains and bound RMSNorm error along a common positive ray."""

from math import sqrt


def gain_word(dot, energy, frac):
    """Select the closest gain in [3/4, 5/4] using integer moments."""
    unit = 1 << frac
    if not energy:
        return unit
    first = max(3*unit//4, min(5*unit//4, (dot*unit)//energy))
    last = max(3*unit//4, min(5*unit//4, first+1))
    return min((first, last), key=lambda word: (energy*word*word-2*dot*unit*word,
                                                abs(word-unit), word))


def fit_words(source, decoded, spans, frac):
    words = []
    for lo, hi in spans:
        dot = sum(source[i]*decoded[i] for i in range(lo, hi))
        energy = sum(decoded[i]**2 for i in range(lo, hi))
        words.append(gain_word(dot, energy, frac))
    return words


def positive_ray_scale(error_cross, source_energy, spectral, bias_length, regularizer):
    coefficient = spectral * (2 if bias_length else 1)
    penalty = 2*bias_length**2 + regularizer
    weight = coefficient * source_energy + penalty
    return max(0.25, 1-coefficient*error_cross/weight) if weight else 1.


def normalized_radius(candidate_energy, spatial_radius, beta, channels, epsilon):
    """Relative receiver bound using an augmented residual ball about the native ray."""
    regularizer = channels * epsilon
    augmented = candidate_energy + regularizer
    radius = spatial_radius**2 + (beta-1)**2 * regularizer
    ratio = radius / augmented
    anchor = max(0., sqrt(candidate_energy) - spatial_radius) / beta
    if ratio >= 1 or not anchor:
        return None
    signal = anchor**2/(anchor**2/channels + epsilon)
    return channels * (2*ratio/(1+sqrt(1-ratio))) / signal


def controls():
    cases = 0
    for frac in (2, 4, 6):
        scale = 1 << frac
        words = range(3*scale//4, 5*scale//4+1)
        for energy in (1, 25, 256):
            for cross in range(-5, 400):
                fit = gain_word(cross, energy, frac)
                expected = min(words, key=lambda x: (energy*x*x-2*cross*scale*x, abs(x-scale), x))
                assert fit == expected
                cases += 1
        assert gain_word(0, 0, frac) == scale
    assert positive_ray_scale(0., 1., 1., 0., 1e-8) == 1.
    assert normalized_radius(1., 0., 1., 128, 1e-8) == 0.
    assert normalized_radius(1., 2., 1., 128, 1e-8) is None
    return cases+6
