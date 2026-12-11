"""Explicit BF16-input / ordered-binary32 paired observation model.

This specifies an IEEE arithmetic model, not the accelerator's actual ISA.
Exact integer structure removes some rounding sites. Remaining projection
allowances use rational bounds; norm/calibration decisions remain FP64
diagnostics rather than an outward-certified native gate.
"""

from fractions import Fraction
import math

import numpy as np

from array_evidence_audit import round_bf16


U = Fraction(1, 2 ** 24)


def planes_for_bound(bound, radix=256):
    if type(bound) is not int or bound < 0 or radix not in (256, 512):
        raise ValueError("Nonnegative integer bound and a BF16-exact radix required")
    planes, maximum = 1, radix // 2 - 1
    while maximum < bound:
        planes += 1
        maximum = maximum * radix + radix // 2 - 1
    return planes


def encode(coefficients, planes, radix=256):
    value = np.asarray(coefficients)
    if value.dtype.kind not in "iu" or planes < 1 or radix not in (256, 512):
        raise ValueError("Integer coefficients and legal plane/radix required")
    remaining = value.astype(np.int64)
    result = []
    for _ in range(planes):
        digit = (remaining + radix // 2) % radix - radix // 2
        result.append(digit.astype(np.int16))
        remaining = (remaining - digit) // radix
    if np.any(remaining):
        raise ValueError("Declared BF16 digit planes do not cover the coefficient")
    return np.stack(result)


def prepare(weight, exponents, signs):
    """Integer proof covers any sum order; exercise actual scaled FP32 BLAS."""
    assert signs.ndim == 3 and weight.shape[0] == signs.shape[-1]
    assert np.all((signs == -1) | (signs == 1))
    lookup = np.repeat(exponents, 256)[:weight.shape[1]]
    codes = np.ldexp(weight, -lookup).astype(np.int32)
    np.testing.assert_array_equal(np.ldexp(codes.astype(float), lookup), weight)
    assert np.abs(codes).max() <= 127
    bounds = np.abs(codes.astype(np.int64)).sum(axis=0)
    assert int(bounds.max()) < 2 ** 24
    assert min(exponents) >= -126 and max(exponents) + math.ceil(math.log2(max(1, int(bounds.max())))) < 126
    r = signs.reshape(-1, signs.shape[-1])
    coefficient = r.astype(float) @ codes.astype(float)
    np.testing.assert_array_equal(coefficient, coefficient.astype(np.int32))
    actual = r.astype(np.float32) @ weight.astype(np.float32)
    np.testing.assert_array_equal(actual.astype(float), np.ldexp(coefficient, lookup))
    return coefficient.astype(np.int32), codes, bounds


def ordered_projection(values, digits, exponents, *, exact_partials=False):
    """K128 sequential adds; scale each plane, then add planes/panels in order."""
    np.testing.assert_array_equal(round_bf16(values).astype(float), values)
    planes, lanes, reduction = digits.shape
    assert reduction == values.shape[1] and np.abs(digits).max() <= 256
    nonzero = np.abs(values[values != 0])
    quantum = 0 if not len(nonzero) else int(np.frexp(nonzero)[1].min()) - 8
    assert quantum + min(0, min(exponents)) >= -126
    maximum = float(nonzero.max()) if len(nonzero) else 0.
    assert maximum * reduction * 256 * sum(256 ** h for h in range(planes)) * math.ldexp(1., max(exponents)) < 2 ** 126
    source = values.astype(np.float32)
    coefficient = digits.astype(np.float32)
    total = np.zeros((len(values), lanes), dtype=np.float32)
    exact_checked = 0
    for first in range(0, reduction, 128):
        last = min(first + 128, reduction)
        partial = np.zeros((len(values), planes, lanes), dtype=np.float32)
        for k in range(first, last):
            partial += source[:, k, None, None] * coefficient[None, :, :, k]
        if exact_partials:
            reference = (values[:, first:last] @ digits[:, :, first:last].reshape(planes * lanes, -1).T).reshape(partial.shape)
            np.testing.assert_array_equal(partial.astype(float), reference)
            exact_checked += partial.size
        for plane in range(planes):
            scaled = np.ldexp(partial[:, plane], exponents[first // 256] + 8 * plane)
            assert scaled.dtype == np.float32
            total += scaled
            assert np.isfinite(total).all()
            assert np.all((total == 0) | (np.abs(total) >= np.finfo(np.float32).tiny))
    return total, exact_checked


def fraction(value):
    return Fraction.from_float(float(value))


def gamma(steps):
    if not 0 <= steps < 2 ** 24:
        raise ValueError("Rounding-depth bound outside the model")
    return Fraction(steps, 2 ** 24 - steps)


def ceil_sqrt(value):
    if value < 0:
        raise ValueError("Nonnegative rational squared radius required")
    result = math.sqrt(float(value))
    while fraction(result) ** 2 < value:
        result = math.nextafter(result, math.inf)
    return result


def allowances(source, candidate, digits, exponents, observed_q, observed_y, banks, probes):
    """Uniform per-row bounds: only K256 maxima and prepared bank metadata.

    Runtime need not use Fractions; this diagnostic makes the envelope exact.
    No extra absolute-value receiving matrix product supplies these bounds.
    """
    planes, _, reduction = digits.shape
    panels = math.ceil(reduction / 128)
    g_x, g_q = gamma(128 + panels * planes), gamma(panels * planes)
    packed = np.abs(digits.astype(np.int64)) * np.array([256 ** h for h in range(planes)])[:, None, None]
    magnitude = packed.sum(axis=0).reshape(banks, probes, reduction)
    y = observed_y.reshape(len(source), banks, probes)
    q = observed_q.reshape(len(source), banks, probes)
    y2, error2 = [], [[], []]
    for bank in range(banks):
        total_y = Fraction(0)
        total_error = [Fraction(0), Fraction(0)]
        metadata = [int(magnitude[bank, :, first:first + 256].max())
                    for first in range(0, reduction, 256)]
        for row in range(len(source)):
            s_x = s_q = Fraction(0)
            for group, first in enumerate(range(0, reduction, 256)):
                last = min(first + 256, reduction)
                scale = fraction(math.ldexp(1., exponents[group]))
                weight = (last - first) * scale * metadata[group]
                s_x += fraction(np.abs(source[row, first:last]).max()) * weight
                s_q += fraction(np.abs(candidate[row, first:last]).max()) * weight
            b_y = g_x * s_x
            subtract = U * (fraction(np.abs(q[row, bank]).max()) + fraction(np.abs(y[row, bank]).max()))
            total_y += b_y ** 2
            for variant, g in enumerate((g_x, g_q)):
                total_error[variant] += (g * s_q + b_y + subtract) ** 2
        y2.append(total_y)
        for variant in range(2):
            error2[variant].append(total_error[variant])
    return error2, y2


def radii(squares, maximum):
    return np.array([[ceil_sqrt(count * bound) for count in range(1, maximum + 1)] for bound in squares])


def guarded_counts(error_energy, reference_energy, error_radii, reference_radii, table):
    """FP64 gate diagnostic; three allowance controls, not native certification."""
    modes, banks, maximum = error_energy.shape
    result = np.empty((modes, 3, 2, 3, 5, 4, maximum), dtype=np.uint16)
    e_norm, y_norm = np.sqrt(error_energy), np.sqrt(reference_energy)
    for scope in range(2):
        for risk in range(3):
            for split in range(5):
                lower, upper = table[scope, risk, split, :maximum].T
                for b, tolerance in enumerate((.005, .01, .02, .05)):
                    for control in range(3):
                        re = 0. if control == 0 else error_radii[:, control - 1]
                        ry = 0. if control == 0 else reference_radii
                        lhs = (e_norm + re) * np.sqrt(upper)
                        rhs = tolerance * np.maximum(0, y_norm - ry) * np.sqrt(lower)
                        selected = (lhs <= rhs) & (y_norm > ry) & (lower > 0)
                        result[:, control, scope, risk, split, b] = selected.sum(axis=1)
    return result
