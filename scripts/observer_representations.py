"""Exact byte-plane and finite-dither observers on the same proposed core.

No new estimator is claimed. Both use a paid integer residual source, one
K256/N128 panel and the unchanged served HIGH/LOW receiving products.
"""

from collections import Counter
import math

import numpy as np

from finite_dither_native import assemble as assemble_dither, pack_bank, packed_product
from native_receiving_kernels import bf16_operand, weight_norms
from native_scalar_gate import ScalarModel, UnsupportedArithmetic, constant, gamma, normal, root_constant
from probe_bank_preparation import preparation_profiles


KINDS = ('exact_planes', 'finite_dither')
OPERATIONS = ('add', 'mul', 'div', 'sqrt', 'ulp_step', 'compare', 'sub', 'scale',
              'rne', 'abs', 'max', 'integer_square', 'integer_add', 'integer_bitop', 'convert_fp32', 'exponent_select')


def primitive_count(work):
    return sum(work.get(key, 0) for key in OPERATIONS)


def encode_source(source, candidate, steps, weight_codes, weight_exponents):
    residual = bf16_operand(candidate - source)
    np.testing.assert_array_equal(residual.astype(float), candidate.astype(float) - source)
    codes = np.empty(source.shape, dtype=np.int32)
    bounds = []
    model = ScalarModel()
    rho = np.float32(0)
    norms = weight_norms(weight_codes, weight_exponents, 256)
    for g, first in enumerate(range(0, source.shape[1], 256)):
        width = min(256, source.shape[1] - first)
        codes[:, first:first + 256] = np.rint(np.ldexp(residual[:, first:first + 256], 7 - steps[:, g, None])).astype(np.int32)
        maxima = normal(np.ldexp(np.ones(len(source), dtype=np.float32), steps[:, g] - 1))
        if np.any(maxima == 0):
            raise UnsupportedArithmetic('Residual metadata underflow')
        bound = model.operation('mul', model.norm(maxima)[1], root_constant(width))
        bounds.append(bound)
        error = normal(np.ldexp(bound, -7)).item()
        if bound and not error:
            raise UnsupportedArithmetic('Residual encoding allowance underflow')
        rho = model.operation('add', rho, model.operation('mul', error, norms[g]))
    if np.abs(codes).max(initial=0) > 64:
        raise UnsupportedArithmetic('Residual exceeds the nearest quantizer half-step')
    model.work.update(sub=source.size, scale=source.size + steps.size + len(bounds), rne=source.size,
        residual_encoding_read_bytes=2 * source.nbytes, residual_encoding_write_bytes=source.size,
        residual_weight_norm_read_bytes=4 * len(bounds))
    return codes, steps - 7, np.array(bounds), rho, model.work


def exact_bank(coefficients):
    c = np.asarray(coefficients)
    if c.dtype != np.int32 or c.ndim != 2 or c.shape[0] != 63 or c.shape[1] < 1:
        raise UnsupportedArithmetic('One63-direction exact integer coefficient bank required')
    low = (c.astype(np.int64) + 128) % 256 - 128
    high = (c.astype(np.int64) - low) // 256
    if np.any((high < -128) | (high > 127)):
        raise UnsupportedArithmetic('Two balanced byte planes cannot contain these coefficients')
    bank = np.zeros((128, c.shape[1]), dtype=np.int32)
    bank[:63], bank[63:126] = low, high
    return bank


def assemble_exact(frame):
    frame = normal(frame)
    if frame.ndim != 2 or frame.shape[1] != 128:
        raise UnsupportedArithmetic('Full N128 FP32 frame required')
    high = normal(np.ldexp(frame[:, 63:126], 8))
    return normal(frame[:, :63] + high)


def integer_norm(codes, exponent, model):
    """Proposed exact INT32 prepared code-square reduction, upward FP32 root.

    Each component has at most63*256 values bounded by128: square sum<2**28.
    This is paid prepared arithmetic, not an arbitrary-rational runtime unit.
    """
    code = np.asarray(codes, dtype=np.int64)
    if not code.size or code.size > 63 * 256 or np.abs(code).max(initial=0) > 128:
        raise UnsupportedArithmetic('Prepared norm component domain failed')
    squared = int(np.square(code).sum())
    assert squared < 2 ** 28
    model.work.update(integer_square=code.size, integer_add=code.size - 1, convert_fp32=1,
                      descriptor_code_read_bytes=code.size)
    upper = np.float32(squared)
    if squared:
        upper = np.nextafter(upper, np.float32(math.inf))
        model.work['ulp_step'] += 1
    root = model.operation('sqrt', upper)
    value = normal(np.ldexp(root, int(exponent))).item()
    model.work['scale'] += 1
    if squared and not value:
        raise UnsupportedArithmetic('Prepared norm scaling underflow')
    return value


def prepare_bank(coefficients, weight_exponents, kind, shifts=None, dither=None):
    if kind == 0:
        bank = exact_bank(coefficients)
        exponents = np.asarray(weight_exponents, dtype=np.int32)
        components = ((slice(0, 63), np.float32(1)), (slice(63, 126), np.float32(256)))
        encoding = Counter(integer_add=3 * coefficients.size, integer_bitop=2 * coefficients.size)
    elif kind == 1:
        bank = pack_bank(coefficients, shifts, dither)
        exponents = np.asarray(weight_exponents, dtype=np.int32) + shifts
        components = ((slice(0, 63), np.float32(1)), (slice(63, 126), np.float32(1 / 256)),
                      (slice(126, 127), np.ldexp(root_constant(63), -9)))
        encoding = Counter(integer_add=2 * coefficients.size, integer_bitop=2 * coefficients.size,
                           fresh_dither_symbols=coefficients.size)
    else:
        raise ValueError('Unknown representation')
    model = ScalarModel()
    weighted, component_norms = [], []
    for g, first in enumerate(range(0, bank.shape[1], 256)):
        total, row = np.float32(0), []
        for selected, multiplier in components:
            bound = integer_norm(bank[selected, first:first + 256], exponents[g], model)
            row.append(bound)
            total = model.operation('add', total, model.operation('mul', bound, multiplier))
        weighted.append(total)
        component_norms.append(row)
    work = model.work + encoding
    work.update(coefficient_encoding_read_bytes=4 * coefficients.size,
                encoded_padded_write_bytes=2 * math.ceil(bank.shape[1] / 256) * 256 * 128)
    return bank, exponents, np.array(weighted), np.array(component_norms), work


def observe(codes, exponents, bank, bank_exponents, weighted_norms, source_bounds, kind):
    frame = packed_product(codes, exponents, bank, bank_exponents)
    value = assemble_exact(frame) if kind == 0 else assemble_dither(frame)
    model = ScalarModel()
    total = np.float32(0)
    for d, w in zip(source_bounds, weighted_norms, strict=True):
        total = model.operation('add', total, model.operation('mul', d, w))
        model.work['prepared_weighted_norm_read_bytes'] += 4
    merge = gamma(len(weighted_norms))
    final = gamma(1 if kind == 0 else 2)
    radius = model.operation('mul', constant(merge + final * (1 + merge), True), total)
    model.work.update(scale=codes.shape[0] * (63 if kind == 0 else 64),
        **({'add': codes.shape[0] * 63} if kind == 0 else {'sub': codes.shape[0] * 126}),
        frame_read_bytes=frame.nbytes, assembled_write_bytes=value.nbytes)
    return frame, value, radius, model.work


def resource_prices(shape, full_rows, accepted):
    """Separate high/low issues, RHS program and physical transfer counts.

    accepted axes are representation/bridge/risk/budget/bank. Prices are
    intentionally unspecified; baseline and policy vectors support different
    explicit nonoverlapping energy ledgers without equating issues to joules.
    """
    m, k, n = shape
    h, j, p = math.ceil(k / 128), math.ceil(k / 256), math.ceil(n / 128)
    groups = (full_rows or m) // m
    baseline = m * h * p
    bh, bl, bank = 2 * h * 128 * p * 128, 2 * j * 256 * p * 128, 2 * j * 256 * 128
    highs, lows, programs, enabled = [], [], [], []
    for profile in preparation_profiles(shape, full_rows):
        low = j / h + j / (h * p)
        on = low + profile['preparation_fraction'] < 1
        highs.append(np.where(accepted, 0., 1.) + profile['preparation_fraction'] if on else np.ones(accepted.shape))
        lows.append(np.full(accepted.shape, low if on else 0.))
        lower = (np.where(accepted, bl - bh, bl) + bank) / groups
        upper = np.full(accepted.shape, (bl + bank) / groups) if groups > 1 else lower
        programs.append(np.stack((lower, upper), axis=-1) + profile['additional_program_bytes_per_group']
                        if on else np.zeros(accepted.shape + (2,)))
        enabled.append(on)
    high, low = np.stack(highs), np.stack(lows)
    return dict(high_issue_fraction=high, low_issue_fraction=low, issue_cost=high + low,
        lhs_bytes=(high + low) * baseline * 256, fp32_return_bytes=(high + low) * baseline * 512,
        fp32_result_tile_updates=(high + low) * baseline * 128,
        high_padded_mac_slots=high * baseline * 128 * 128,
        low_padded_mac_slots=low * baseline * 256 * 128,
        extra_program_bytes=np.stack(programs), enabled=np.array(enabled), baseline_issues=baseline,
        baseline_rhs_program_bytes=bh / groups)
