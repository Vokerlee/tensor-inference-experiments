"""Paid INT8 residual observer and outward descriptors for fixed sign banks.

This changes observer arithmetic, never the served receiving products. All
native operations use the existing normal FP32 / exact INT32 specifications.
Spectral values are unpaid numerical diagnostics, not upper certificates.
"""

from collections import Counter
import math

import numpy as np

from native_receiving_kernels import bf16_operand, high_product, low_product, weight_norms
from native_scalar_gate import ScalarModel, UnsupportedArithmetic, constant, gamma, normal, root_constant
from probe_bank_preparation import preparation_profiles


OPERATIONS = ('add', 'mul', 'div', 'sqrt', 'ulp_step', 'compare', 'sub', 'scale', 'rne', 'abs', 'max')
CONTROLS = ('frobenius', 'delta_gram', 'both_grams', 'unpaid_spectral')


def scaled_norm(model, maxima, columns):
    """Upper norm from one already acquired maximum per source row."""
    return model.operation('mul', model.norm(maxima)[1], root_constant(columns))


def gram_descriptor(values):
    """Gershgorin upper operator norm, including native Gram rounding."""
    values = bf16_operand(values)
    gram = high_product(values, values)
    model = ScalarModel()
    rows = np.array([model.norm(row)[1] for row in values], dtype=np.float32)
    total = np.float32(0)
    for row in rows:
        total = model.operation('add', total, row)
    gh, gm = gamma(128), gamma(math.ceil(values.shape[1] / 128))
    factor = constant(gh + gm + gh * gm, True)
    bound = np.float32(0)
    for i, row in enumerate(gram):
        entry_sum = np.float32(0)
        for value in row:
            entry_sum = model.operation('add', entry_sum, abs(value))
        allowance = model.operation('mul', factor, model.operation('mul', rows[i], total))
        upper = model.operation('add', entry_sum, allowance)
        model.work['abs'] += len(row)
        model.work['compare'] += 1
        bound = max(bound, upper)
    model.work['gram_result_read_bytes'] += gram.nbytes
    return model.operation('sqrt', bound), gram, model.work


def prepare_observer(coefficients, weight_exponents):
    """One fixed bank, common per-K256 grids; no resampling on failure.

    Coefficient preparation itself is paid separately by preparation_profiles.
    BF16-sized padded programming is retained even for eight-bit codes.
    """
    c = np.asarray(coefficients, dtype=np.int32)
    if c.ndim != 2 or len(c) != 63:
        raise ValueError('One unchanged 63-direction bank required')
    groups = math.ceil(c.shape[1] / 256)
    if len(weight_exponents) != groups:
        raise ValueError('One weight exponent per reduction block required')
    codes = np.empty_like(c)
    v, v8, delta = [np.empty(c.shape, dtype=np.float32) for _ in range(3)]
    exponents, block_norms = [], []
    base = ScalarModel()
    for g, first in enumerate(range(0, c.shape[1], 256)):
        block = c[:, first:first + 256]
        maximum = int(np.abs(block.astype(np.int64)).max(initial=0))
        exponent = math.ceil(math.log2(maximum / 127)) if maximum else 0
        encoded = np.rint(np.ldexp(block.astype(np.float64), -exponent)).astype(np.int32)
        if np.abs(encoded).max(initial=0) > 127:
            raise UnsupportedArithmetic('Prepared observer code overflow')
        codes[:, first:first + 256] = encoded
        exponent += int(weight_exponents[g])
        exponents.append(exponent)
        v[:, first:first + 256] = np.ldexp(block.astype(np.float32), int(weight_exponents[g]))
        v8[:, first:first + 256] = np.ldexp(encoded.astype(np.float32), exponent)
        delta[:, first:first + 256] = v[:, first:first + 256] - v8[:, first:first + 256]
        block_norms.append(base.norm(v8[:, first:first + 256])[1])
    # Exact remainder in BF16 is checked, not assumed for arbitrary banks.
    bf16_operand(v8)
    bf16_operand(delta)
    normal(v)
    base.work.update(abs=c.size, max=c.size - groups, scale=3 * c.size,
                     rne=c.size, sub=c.size, observer_encoding_read_bytes=4 * c.size,
                     observer_encoding_write_bytes=3 * 4 * c.size)
    vf = base.norm(np.array(block_norms))[1]
    df = base.norm(delta)[1]
    vg, gv, vw = gram_descriptor(v8)
    dg, gd, dw = gram_descriptor(delta)
    descriptors = np.array([[vf, df], [vf, dg], [vg, dg],
        [np.linalg.norm(v8.astype(float), 2), np.linalg.norm(delta.astype(float), 2)]], dtype=np.float64)
    work = [base.work, base.work + dw, base.work + dw + vw, base.work]
    return dict(codes=codes, exponents=np.array(exponents), values=v8, delta=delta,
                original=v, block_norms=np.array(block_norms), descriptors=descriptors,
                grams=np.stack((gv, gd)), preparation_work=[dict(w) for w in work])


def source_metadata(source, candidate, steps, weight_codes, weight_exponents, *, include_residual=True):
    """Cheap bounds from primary-quantizer row maxima and its existing steps.

    The producer recomputes maxima to expose this reference specification;
    counters identify them as existing quantizer metadata, not a second scan.
    Quantizer construction/observation encoding remain separate paid work.
    """
    model = ScalarModel()
    k = source.shape[1]
    maxima, qmaxima, dnorms = [], [], []
    for g, first in enumerate(range(0, k, 256)):
        columns = min(256, k - first)
        amax = np.max(np.abs(source[:, first:first + columns]), axis=1)
        qmax = np.ldexp(np.rint(np.ldexp(amax, -steps[:, g])), steps[:, g])
        np.testing.assert_array_equal(qmax, np.max(np.abs(candidate[:, first:first + columns]), axis=1))
        maxima.append(amax)
        qmaxima.append(qmax)
        if include_residual:
            dnorms.append(scaled_norm(model, np.ldexp(np.ones(len(source), dtype=np.float32), steps[:, g] - 1), columns))
    model.work.update(primary_maximum_metadata_read_bytes=4 * steps.size,
                     scale=(3 if include_residual else 2) * steps.size, rne=steps.size)
    sums = []
    norms = []
    metadata = {w: weight_norms(weight_codes, weight_exponents, w) for w in (128, 256)}
    for width, observed in ((128, maxima), (256, qmaxima)):
        total, row = np.float32(0), []
        for i, first in enumerate(range(0, k, width)):
            bound = scaled_norm(model, observed[first // 256], min(width, k - first))
            row.append(bound)
            total = model.operation('add', total, model.operation('mul', bound, metadata[width][i]))
            model.work['weight_norm_metadata_read_bytes'] += 4
        sums.append(total)
        norms.append(row)
    gh, gm = gamma(128), gamma(math.ceil(k / 128))
    high = model.operation('mul', constant(gh + gm + gh * gm, True), sums[0])
    low = model.operation('mul', constant(gamma(math.ceil(k / 256)), True), sums[1])
    radius = model.operation('add', high, low)
    dbound, error_bound = None, None
    if include_residual:
        dbound = model.norm(np.array(dnorms))[1]
        error_bound = normal(np.ldexp(dbound, -7)).item()
        model.work['scale'] += 1
        if dbound and not error_bound:
            raise UnsupportedArithmetic('Residual encoding allowance underflow')
    return dict(kernel_radius=radius, high=high, low=low,
                source_norm_bounds=norms, residual_block_bounds=np.array(dnorms),
                residual_bound=dbound, residual_encoding_bound=error_bound, model=model)


def observe(source, candidate, steps, prepared, metadata):
    residual = candidate - source
    codes = np.empty(source.shape, dtype=np.int32)
    for g, first in enumerate(range(0, source.shape[1], 256)):
        codes[:, first:first + 256] = np.rint(np.ldexp(
            residual[:, first:first + 256], 7 - steps[:, g, None])).astype(np.int32)
    if np.abs(codes).max(initial=0) > 64:
        raise UnsupportedArithmetic('Nearest residual outside the known half-step')
    observation = low_product(codes, steps - 7, prepared['codes'], prepared['exponents'])
    model = ScalarModel()
    total = np.float32(0)
    for d, v in zip(metadata['residual_block_bounds'], prepared['block_norms'], strict=True):
        total = model.operation('add', total, model.operation('mul', d, v))
    native = model.operation('mul', constant(gamma(len(prepared['exponents'])), True), total)
    radii, works = [], []
    for i, (v, d) in enumerate(prepared['descriptors']):
        control = ScalarModel()
        # The unpaid spectral row is only a numerical diagnostic. It does
        # not inherit the certificate of outward FP32 prepared descriptors.
        first = control.operation('mul', metadata['residual_encoding_bound'], np.float32(v))
        second = control.operation('mul', metadata['residual_bound'], np.float32(d))
        radii.append(control.operation('add', control.operation('add', first, second), native))
        work = model.work + control.work
        work.update(sub=source.size, scale=source.size, rne=source.size,
                    residual_encoding_read_bytes=2 * source.nbytes,
                    residual_encoding_write_bytes=source.size)
        works.append(dict(work))
    return observation, np.array(radii), native, works, codes


def resource_prices(shape, full_rows, accepted):
    """Six inherited preparation scenarios, three certificates plus oracle.

    No claim about cycles/energy follows from normalized array issue counts.
    RHS padding and 128 FP32 output scalars are preserved.
    """
    m, k, n = shape
    h, j, p = math.ceil(k / 128), math.ceil(k / 256), math.ceil(n / 128)
    scope = full_rows or m
    groups = scope // m
    baseline = m * h * p
    bh, bl = 2 * h * 128 * p * 128, 2 * j * 256 * p * 128
    bank, gram_bank = 2 * j * 256 * 128, 2 * h * 128 * 128
    issues, programs, enabled = [], [], []
    for profile in preparation_profiles(shape, full_rows):
        multiplier = profile['preparation_passes'] * profile['packed_banks'] / profile['consumed_visits']
        one_issue, one_program, one_on = [], [], []
        for control, grams in enumerate((0, 1, 2, 0)):
            base = j / h + j / (h * p) + profile['preparation_fraction'] + multiplier * grams * 63 / (scope * p)
            on = base < 1
            a = accepted[control]
            one_issue.append(np.where(a, base, 1 + base) if on else np.ones(a.shape))
            lower = (np.where(a, bl - bh, bl) + bank + multiplier * grams * gram_bank) / groups
            upper = np.full(a.shape, (bl + bank + multiplier * grams * gram_bank) / groups) if groups > 1 else lower
            one_program.append(np.stack((lower, upper), axis=-1) + profile['additional_program_bytes_per_group']
                               if on else np.zeros(a.shape + (2,)))
            one_on.append(on)
        issues.append(one_issue)
        programs.append(one_program)
        enabled.append(one_on)
    return np.array(issues), np.array(programs), np.array(enabled), baseline
