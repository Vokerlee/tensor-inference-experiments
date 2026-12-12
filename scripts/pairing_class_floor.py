"""Exact lower bounds for any independent-pair law inside logical K256 packets.

All preparation and reference products are offline research controls. This
module supplies no native accelerator certificate or runtime GEMM observer.
"""

from fractions import Fraction as F
from math import isqrt

import numpy as np

from array_evidence_audit import array_identity


P = 256
EPSILON = F(1, 2**20)


def bf16_values(values):
    values = np.asarray(values, dtype=np.float64)
    words = values.astype(np.float32)
    if (not np.isfinite(words).all() or not np.array_equal(words.astype(float), values)
            or np.any(words.view(np.uint32) & 65535)):
        raise ValueError('Exact finite BF16 values are required')
    return values


def receiver_metadata(weight, exponents):
    weight = bf16_values(weight)
    n, k = weight.shape
    if not 1 <= n <= 1152 or not 1 <= k <= 4096 or len(exponents) != (k + 255) // 256:
        raise ValueError('Bounded full-output W8 matrix and complete exponents required')
    diagonal = np.empty(k, dtype=np.int64)
    rho = np.zeros(k, dtype=np.int16)
    witness = np.full(k, -1, dtype=np.int32)
    gram_identities, lengths, weight_squared = [], [], F()
    for group, first in enumerate(range(0, k, 256)):
        block = np.ldexp(weight[:, first:first + 256], -int(exponents[group]))
        if np.any(block != np.rint(block)) or np.abs(block).max(initial=0) > 127:
            raise ValueError('Exact signed W8 group codes required')
        codes = block.astype(np.int64)
        gram = codes.T @ codes  # OFFLINE preparation, exact bounded integers.
        d = np.diag(gram)
        width = len(d)
        diagonal[first:first + width] = d
        lengths.append(width)
        gram_identities.append(array_identity(gram))
        weight_squared += int(d.sum()) * F(2) ** (2 * int(exponents[group]))
        for i in range(width):
            if not d[i]:
                assert not gram[i].any()
                continue
            numerator, denominator, partner = 0, 1, -1
            for j in range(width):
                if j == i or not d[j]:
                    continue
                c, dj = int(gram[i, j]), int(d[j])
                if c * c * denominator > numerator * dj:
                    numerator, denominator, partner = c * c, dj, j
            if partner >= 0:
                target, base = P * P * numerator, int(d[i]) * denominator
                ceiling = isqrt(target // base)
                ceiling += ceiling * ceiling * base < target
                assert 1 <= ceiling <= P
                rho[first + i], witness[first + i] = ceiling, first + partner
    return dict(diagonal=diagonal, correlation_q256=rho, maximizing_partner=witness,
                logical_lengths=lengths, gram_identities=gram_identities,
                weight_squared=weight_squared, weight_exponents=list(map(int, exponents)))


def exact_floors(counts, source_exponents, metadata):
    counts = np.asarray(counts)
    if (counts.ndim != 2 or counts.shape[1] != len(metadata['diagonal'])
            or np.any((counts < 0) | (counts >= P))
            or not np.issubdtype(counts.dtype, np.integer)):
        raise ValueError('Complete finite P256 counts required')
    if source_exponents.shape != (len(counts), len(metadata['logical_lengths'])):
        raise ValueError('Complete source exponents required')
    words = np.empty(source_exponents.shape, dtype=np.int64)
    result = [F() for _ in counts]
    for group, first in enumerate(range(0, counts.shape[1], 256)):
        block = counts[:, first:first + 256].astype(np.int64)
        coefficients = (P - metadata['correlation_q256'][first:first + 256].astype(np.int64)) * metadata['diagonal'][first:first + 256]
        total = (coefficients[None] * block * (P - block)).sum(axis=1)
        if np.any(total < 0) or np.any(total >= 2**55):
            raise ValueError('Exact positive integer accumulator contract failed')
        words[:, group] = total
        for row, value in enumerate(total):
            power = 2 * (metadata['weight_exponents'][group] + int(source_exponents[row, group]))
            result[row] += int(value) * F(2) ** power / P**3
    return result, words


def quantization_residual(source, nearest):
    source, nearest = bf16_values(source), bf16_values(nearest)
    if source.shape != nearest.shape:
        raise ValueError('Matching source and nearest candidate required')
    active = nearest != 0
    if (np.any(np.signbit(source[active]) != np.signbit(nearest[active]))
            or np.any(np.abs(nearest[active]) > 2 * np.abs(source[active]))
            or np.any(np.abs(source[active]) > 2 * np.abs(nearest[active]))):
        raise ValueError('Sterbenz or exact zero-code subtraction required')
    return bf16_values(nearest - source)


def ordered_error_product(delta, weight):
    delta, weight = bf16_values(delta), bf16_values(weight)
    if (delta.ndim != 2 or weight.ndim != 2 or delta.shape[1] != weight.shape[1]
            or not 1 <= delta.shape[1] <= 4096):
        raise ValueError('Matching bounded BF16 matrices required')
    result = np.zeros((len(delta), len(weight)), dtype=np.float64)
    for i in range(delta.shape[1]):
        product = delta[:, i, None] * weight[None, :, i]
        result += product
    if not np.isfinite(result).all():
        raise ValueError('Finite IEEE FP64 product required')
    return result


def exact_reference_upper(delta, observed, weight_squared):
    k = delta.shape[1]
    gamma = F(2 * k, 2**53 - 2 * k)
    records = []
    for x, y in zip(delta, observed, strict=True):
        source_squared = sum((F(float(v))**2 for v in x), F())
        observed_squared = sum((F(float(v))**2 for v in y), F())
        radius_squared = gamma**2 * source_squared * weight_squared
        upper = (1 + EPSILON) * observed_squared + (1 + 1 / EPSILON) * radius_squared
        records.append(dict(source_squared=source_squared, observed_squared=observed_squared,
                            radius_squared=radius_squared, upper=upper))
    return records, gamma
