"""Conditional probe-admission ceilings, not a deployed norm estimator.

Hsu--Kakade--Zhang's centered Gaussian comparison supplies the quadratic MGF.
For s independent sign rows, normalization by ||Z||F² gives an MGF no larger
than (1-2*theta)^(-s/2). Its Chernoff rate also bounds admission itself.
All numerical calibrations assume the stated real-operation joint law;
these FP64 constants are not outward-certified native implementations.
"""

import math

import numpy as np


CALIBRATIONS = ("hkz_closed", "optimized_mgf")
PROBE_RISKS = (0.05, 0.01, 0.001)
PROBE_COUNTS = tuple(range(1, 128))
LAYOUTS = ("optimistic_one_plane", "bounded_signed_byte_planes")
PRICES = (1.0, 1.25, 1.5)


def calibration(probes, risk, method):
    if type(probes) is not int or probes < 1 or not 0 < risk < 1:
        raise ValueError("Positive integer probe count and risk in (0,1) required")
    tail = -math.log(risk)
    upper = probes + 2 * math.sqrt(probes * tail) + 2 * tail
    if method == "hkz_closed":
        return upper
    if method != "optimized_mgf":
        raise ValueError("Unknown probe calibration")
    lower = float(probes)
    for _ in range(80):
        middle = (lower + upper) / 2
        ratio = (middle - probes) / probes
        rate = probes * (ratio - math.log1p(ratio)) / 2
        if rate >= tail:
            upper = middle
        else:
            lower = middle
    return math.nextafter(upper, math.inf)


def admission_ceiling(radius_squared, reference_squared, budgets, source_risks,
                      probes, probe_risk, method):
    radius = np.sqrt(radius_squared)[:, None, :]
    norm = math.sqrt(float(reference_squared))
    epsilon = np.asarray(budgets)[None, :, None]
    alpha = np.asarray(source_risks)[:, None, None]
    if (np.any(radius_squared < 0) or reference_squared < 0
            or np.any(epsilon <= 0) or np.any(alpha <= 0) or np.any(alpha >= 1)):
        raise ValueError("Nonnegative energies and positive valid tolerances/risks required")
    c = calibration(probes, probe_risk, method)
    ratio = np.divide(radius, norm + radius, out=np.zeros_like(radius), where=norm + radius > 0)
    threshold = c * ((1 + epsilon) / epsilon * ratio)**2
    markov = np.divide(probes, threshold, out=np.ones_like(threshold), where=threshold > 0)
    above_mean = threshold > probes
    gap = np.maximum(threshold / probes - 1, 0)
    rate = probes * np.maximum(gap - np.log1p(gap), 0) / 2
    # Capping the exponent raises a vanishing tail, rather than underflowing it.
    exponential = np.where(above_mean, np.exp(-np.minimum(rate, 700)), 1.0)
    beta = np.minimum.reduce((np.ones_like(threshold), markov, exponential))
    upper = alpha + (1 - alpha) * beta
    impossible = radius_squared[:, None, :] > epsilon**2 * reference_squared
    upper = np.minimum(upper, np.where(impossible, np.minimum(1, alpha + probe_risk), 1))
    upper = np.where(radius == 0, 1, upper)
    return upper


def coefficient_planes(columns):
    """Cover ±127N integer sums using full signed-byte balanced radix planes."""
    if type(columns) is not int or columns < 1:
        raise ValueError("Positive complete output width required")
    planes, positive_limit = 0, 0
    while positive_limit < 127 * columns:
        positive_limit = positive_limit * 256 + 127
        planes += 1
    return planes


def slots_for(columns, probes, layout):
    if layout == "optimistic_one_plane":
        return probes
    if layout == "bounded_signed_byte_planes":
        return probes * coefficient_planes(columns)
    raise ValueError("Unknown coefficient layout")


def prefix_prices(shape, slots, paired_price):
    rows, reduction, columns = shape
    if min(shape) < 1 or not 0 < slots < 128:
        raise ValueError("A useful first panel requires positive shape and 1..127 probe slots")
    high = rows * ((columns + 127) // 128) * ((reduction + 127) // 128)
    low = rows * ((reduction + 255) // 256)
    accepted = low * ((columns + slots + 127) // 128) / high
    rejected = paired_price + low / high
    if accepted > rejected:
        raise ValueError("This acquisition comparison requires decreasing cost in acceptance")
    return accepted, rejected, high


def cost_lower(upper_acceptance, accepted, rejected):
    return upper_acceptance * accepted + (1 - upper_acceptance) * rejected
