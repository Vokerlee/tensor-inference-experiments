"""Relative direction and normalized-occupation bounds for an output error ball."""

from math import floor, inf, nextafter, sqrt


def signed_band(value, radius, bits):
    """Encode an axial error into equal intervals of the enclosing radius."""
    if not radius or value == 0 and not bits:
        return -radius, radius
    levels = 1 << bits
    step = (2 * radius) / levels
    index = min(levels - 1, max(0, floor((value + radius) / step)))
    lower = nextafter(-radius + index * step, -inf)
    upper = nextafter(-radius + (index + 1) * step, inf)
    assert lower <= value <= upper
    return lower, upper


def direction_ball(length, radius, axial):
    """Return a sharp squared-chord bound for a restricted ball in dimension >=2.

    The acute case uses the exact maximizing axial coordinate. When the
    interval permits a nonpositive reference axis, a diameter bound applies.
    """
    lo, hi = max(-radius, axial[0]), min(radius, axial[1])
    assert lo <= hi
    if not length or length + lo <= 0:
        return 4.0
    extremum = min(max(-radius**2 / length, lo), hi)
    tangent_squared = max(0, (radius-extremum) * (radius+extremum)) / (length + extremum)**2
    root = sqrt(1 + tangent_squared)
    return 2 * tangent_squared / (root * (root + 1))


def ellipsoid_axial_diagonal(length, radius, tangential_radius):
    """Exact squared angular chord for an aligned axially decoupled ellipsoid."""
    if length <= radius:
        return 4.0
    tangent_squared = tangential_radius**2 / ((length-radius) * (length+radius))
    root = sqrt(1 + tangent_squared)
    return 2 * tangent_squared / (root * (root + 1))


def rms_energy_bounds(length, radius, axial, epsilon_mass, channels):
    """Bound normalized absolute SSE and reference energy at the same receiver."""
    lo, hi = max(-radius, axial[0]), min(radius, axial[1])
    assert lo <= hi and epsilon_mass > 0
    minimum_length = max(0.0, length + lo)
    maximum_energy = max(minimum_length**2, length**2 + 2 * length * hi + radius**2)
    minimum_energy = minimum_length**2
    observed = length / sqrt(length**2 + epsilon_mass)
    lower = minimum_length / sqrt(minimum_energy + epsilon_mass)
    upper = sqrt(maximum_energy / (maximum_energy + epsilon_mass))
    chord = direction_ball(length, radius, (lo, hi))
    error = max((observed - endpoint)**2 + observed * endpoint * chord for endpoint in (lower, upper))
    return channels * error, channels * lower**2
