"""Offline attribution of radius and norm-observation conservatism.

Candidate geometry and actual error are unpaid diagnostic oracles. Neither
is proposed as free runtime information or an extra receiving GEMM.
"""

import math

import numpy as np

from norm_probe_ceiling import calibration


COUNTS = tuple(range(1, 128))
OBSERVERS = ("hkz_closed", "optimized_mgf", "geometry_hkz")
NUMERATORS = ("source_radius", "actual_error_oracle")
RISKS = (0.05, 0.01, 0.001)
BUDGETS = (0.02, 0.05)
COMPARISONS = 8 * 4 * len(NUMERATORS) * len(OBSERVERS) * len(RISKS) * len(BUDGETS) * len(COUNTS)


def geometry(output):
    if output.ndim != 2 or not np.isfinite(output).all():
        raise ValueError("A finite candidate matrix is required")
    gram = output @ output.T
    energy = float(np.trace(gram))
    spectrum = np.linalg.eigvalsh(gram)
    if energy == 0:
        return dict(energy=0., nu=0., largest_fraction=0.), spectrum
    nu = float(np.square(gram).sum() / energy**2)
    largest = float(spectrum[-1] / energy)
    return dict(energy=energy, nu=nu, largest_fraction=largest), spectrum


def calibrations(profile):
    table = np.empty((len(OBSERVERS), len(RISKS), len(COUNTS)))
    for d, risk in enumerate(RISKS):
        t = -math.log(risk)
        for i, count in enumerate(COUNTS):
            table[0,d,i] = calibration(count, risk, "hkz_closed")
            table[1,d,i] = calibration(count, risk, "optimized_mgf")
            bound = count + 2 * math.sqrt(count * profile["nu"] * t) + 2 * profile["largest_fraction"] * t
            # Each deterministic threshold has the same risk; the smaller
            # valid one remains valid without a union over two random events.
            table[2,d,i] = min(table[1,d,i], bound)
    return table


def admissions(energies, numerators_squared, constants):
    factors = ((1 + np.asarray(BUDGETS)) / np.asarray(BUDGETS))**2
    threshold = np.asarray(numerators_squared)[:,None,None,None,None] * constants[None,:,:,None,:] * factors[None,None,None,:,None]
    return (energies[:,None,None,None,None,:] >= threshold[None]).sum(axis=0)


def intervals(successes, trials=1024):
    margin = math.sqrt(math.log(2 * COMPARISONS / .01) / (2 * trials))
    rate = successes / trials
    return np.stack((np.maximum(0,rate-margin),rate,np.minimum(1,rate+margin)),axis=-1)


def prices(shape, layout, paired_price):
    rows, reduction, columns = shape
    planes = 1
    while 127 * (256**planes - 1) // 255 < 127 * columns:
        planes += 1
    slots = np.asarray(COUNTS) * (1 if layout == 0 else planes)
    valid = slots < 128
    high = rows * math.ceil(columns/128) * math.ceil(reduction/128)
    first = rows * math.ceil(reduction/256)
    accepted = first * ((columns + slots + 127)//128) / high
    rejected = paired_price + first/high
    return valid, accepted, rejected, high


def costs(rate_intervals, shape):
    # Input axes: numerator, observer, risk, budget, count, lower/point/upper.
    result = np.full((2,3,3,2,2,3,127,3), np.inf)
    for layout in range(2):
        for p, price in enumerate((1.,1.25,1.5)):
            valid, accept, reject, _ = prices(shape,layout,price)
            result[:,:,:,:,layout,p,valid] = (reject + (accept[valid,None]-reject) *
                rate_intervals[...,valid,::-1])
    return result
