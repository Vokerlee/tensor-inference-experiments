"""Proposed full-signed8 K256/N128 observer with127 useful bank columns.

Unchanged receiving kernels keep their existing restricted-code contract.
No additional complete receiving GEMM is used by this observation primitive.
"""

from fractions import Fraction
import math

import numpy as np

from native_receiving_kernels import weight_norms
from native_scalar_gate import (ScalarModel, UnsupportedArithmetic, constant,
                                gamma, normal, rational, root_constant)


def fixed_shifts(weight_codes):
    """Only fixed weight L1 bounds choose the scale, never realized signs."""
    w = np.asarray(weight_codes)
    if w.dtype != np.int32 or w.ndim != 2 or min(w.shape) < 1 or np.any((w < -127) | (w > 127)):
        raise UnsupportedArithmetic('Fixed signed weight codes required')
    shifts, bounds = [], []
    for first in range(0, w.shape[1], 256):
        bound = int(np.abs(w[:, first:first + 256].astype(np.int64)).sum(axis=0).max(initial=0))
        shift = 0
        while bound > 126 * (1 << shift):
            shift += 1
        if shift > 8:
            raise UnsupportedArithmetic('Weight-bound grid is incompatible with256-point dither')
        shifts.append(shift)
        bounds.append(bound)
    return np.array(shifts, dtype=np.int32), np.array(bounds, dtype=np.int64)


def pack_bank(coefficients, shifts, dither):
    """Pack63 q,63 signed dither,one centering andone padded zero column."""
    c, u = np.asarray(coefficients), np.asarray(dither)
    if (c.dtype != np.int32 or c.ndim != 2 or c.shape[0] != 63 or
            u.shape != c.shape or u.dtype != np.int32 or np.any((u < -128) | (u > 127))):
        raise UnsupportedArithmetic('One63-direction integer bank and full signed dither required')
    shifts = np.asarray(shifts)
    if shifts.shape != (math.ceil(c.shape[1] / 256),) or shifts.dtype.kind not in 'iu' or np.any(shifts > 8) or np.any(shifts < 0):
        raise UnsupportedArithmetic('Compatible fixed POT shifts required')
    bank = np.zeros((128, c.shape[1]), dtype=np.int32)
    for g, first in enumerate(range(0, c.shape[1], 256)):
        block = c[:, first:first + 256].astype(np.int64)
        if np.abs(block).max(initial=0) > 126 * (1 << int(shifts[g])):
            raise UnsupportedArithmetic('Containing code range failed; do not clip or resample')
        phase = block * (256 >> int(shifts[g]))
        bank[:63, first:first + 256] = (phase + u[:, first:first + 256] + 128) // 256
    bank[63:126] = u
    bank[126] = 1
    return bank


def packed_product(source_codes, source_exponents, bank, bank_exponents):
    """Exact INT32 tiles and POT scaling; ordered normal FP32 tile merges."""
    d, b = np.asarray(source_codes), np.asarray(bank)
    if (d.dtype != np.int32 or d.ndim != 2 or min(d.shape) < 1 or np.any((d < -64) | (d > 64)) or
            b.dtype != np.int32 or b.shape != (128, d.shape[1]) or np.any((b < -128) | (b > 127))):
        raise UnsupportedArithmetic('Residual codes<=64 and full signed8 N128 bank required')
    groups = math.ceil(d.shape[1] / 256)
    sx, sb = np.asarray(source_exponents), np.asarray(bank_exponents)
    if sx.shape != (len(d), groups) or sb.shape != (groups,) or sx.dtype.kind not in 'iu' or sb.dtype.kind not in 'iu':
        raise UnsupportedArithmetic('One exact exponent per declared row/block required')
    result = np.zeros((len(d), 128), dtype=np.float32)
    for g, first in enumerate(range(0, d.shape[1], 256)):
        partial = d[:, first:first + 256] @ b[:, first:first + 256].T
        # Every ordered partial has absolute sum <=256*64*128=2**21.
        value = np.ldexp(partial.astype(np.float32), sx[:, g, None] + sb[g])
        if np.any((partial != 0) & (value == 0)):
            raise UnsupportedArithmetic('Packed product scaling underflow')
        normal(value)
        result += value
        normal(result)
    return result


def assemble(frame):
    """Two exact POT scalings and two specified FP32 subtractions per output."""
    frame = normal(frame)
    if frame.ndim != 2 or frame.shape[1] != 128:
        raise UnsupportedArithmetic('Complete N128 FP32 output frame required')
    second = np.ldexp(frame[:, 63:126], -8)
    center = np.ldexp(frame[:, 126:127], -9)
    if (np.any((frame[:, 63:126] != 0) & (second == 0)) or
            np.any((frame[:, 126:127] != 0) & (center == 0))):
        raise UnsupportedArithmetic('Assembly scale underflow')
    normal(second)
    normal(center)
    intermediate = normal(frame[:, :63] - second)
    return normal(intermediate - center)


def arithmetic_radius(source_exponents, bank, bank_exponents, model):
    """Cheap sufficient native observer radius, with paid outward work.

    Static bank norms are prepared metadata. Runtime D8 block norms use its
    known code limit64 and scales, not an uncharged pass over all source data.
    This covers the packed merge and assembly only, not D-D8 or receiving errors.
    """
    sx = np.asarray(source_exponents)
    k, groups = bank.shape[1], math.ceil(bank.shape[1] / 256)
    if sx.ndim != 2 or sx.shape[1] != groups:
        raise ValueError('Matching source metadata required')
    norms = weight_norms(bank, bank_exponents, 256)
    total = np.float32(0)
    for g, first in enumerate(range(0, k, 256)):
        maximum = normal(np.ldexp(np.full(len(sx), 64., dtype=np.float32), sx[:, g]))
        if np.any(maximum == 0):
            raise UnsupportedArithmetic('Source-bound metadata underflow')
        bound = model.operation('mul', model.norm(maximum)[1], root_constant(min(256, k - first)))
        total = model.operation('add', total, model.operation('mul', bound, norms[g]))
        model.work['prepared_block_norm_read_bytes'] += 4
        model.work['scale'] += len(sx)
    # T maps128 packed outputs to63 assembled ones; its squared norm is
    # 1+2**-16+63*2**-18. Assembly uses only two rounded subtractions.
    transform = rational(root_constant(1 + Fraction(1, 2 ** 16) + Fraction(63, 2 ** 18)))
    assembly = 1 + Fraction(1, 256) + rational(root_constant(63)) / 512
    factor = constant(transform * gamma(groups) + gamma(2) * assembly * (1 + gamma(groups)), True)
    radius = model.operation('mul', factor, total)
    return radius, norms
