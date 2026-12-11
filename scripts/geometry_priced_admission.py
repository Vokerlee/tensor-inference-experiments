"""A fixed-count, lower-tail opportunity test with a paid source Gram.

Classical two-moment/Chernoff reasoning, not a new concentration theorem.
Exact scalar accounting below is an offline oracle for future outward native
reductions. Native gate/task quality/physical energy are not certified here.
"""

from fractions import Fraction as F
import math

import numpy as np


CONTROLS = ('source_frobenius', 'source_native_gram',
            'weight_spectral_oracle', 'error_operator_oracle')
BUDGETS = (.005, .01, .02, .05)


def upper32(value):
    result = np.float32(float(value))
    if not np.isfinite(result):
        raise ValueError('Finite FP32 descriptor required')
    if F.from_float(float(result)) < value:
        result = np.nextafter(result, np.float32(np.inf))
    if not np.isfinite(result) or (result != 0 and result < np.finfo(np.float32).tiny):
        raise ValueError('Normal-or-zero finite FP32 descriptor required')
    return result


def source_geometry(d):
    """Model ordered FP32 Gram and bound its ideal source spectral norm.

    Source BF16 exactness and a common normal product lattice are required.
    Rational reductions price no on-chip rational hardware; this is a screen.
    """
    if d.ndim != 2 or not min(d.shape) or not np.isfinite(d).all():
        raise ValueError('Finite nonempty residual matrix required')
    f = d.astype(np.float32)
    words = f.view(np.uint32)
    if not np.array_equal(f.astype(float), d) or np.any(words & 65535):
        raise ValueError('Exact BF16 residual required')
    fractions = [[F.from_float(float(v)) for v in row] for row in d]
    quantum = min((-(v.denominator.bit_length() - 1) for row in fractions for v in row if v), default=0)
    if 2 * quantum < -126 or 2 * d.shape[1] >= 2 ** 24:
        raise ValueError('Normal product lattice and standard gamma domain required')
    squared = [sum((v * v for v in row), F(0)) for row in fractions]
    row_up = []
    for square in squared:
        value = math.sqrt(float(square))
        while F.from_float(value) ** 2 < square:
            value = math.nextafter(value, math.inf)
        row_up.append(F.from_float(value))
    gram = np.zeros((len(d), len(d)), dtype=np.float32)
    for column in f.T:
        gram += column[:, None] * column[None, :]
    if not np.isfinite(gram).all():
        raise ValueError('Finite ordered Gram required')
    gamma = F(2 * d.shape[1], 2 ** 24 - 2 * d.shape[1])
    total_rows = sum(row_up, F(0))
    rowsums = [sum((F.from_float(abs(float(v))) for v in row), F(0))
               + gamma * row_up[i] * total_rows for i, row in enumerate(gram)]
    return dict(native_gram=gram, frobenius_upper=upper32(sum(squared, F(0))),
                gram_upper=upper32(max(rowsums)), common_exponent=quantum,
                row_norm_upper=np.array([float(v) for v in row_up]))


def log_tail(mean_upper, target, operator_upper, count):
    """CDF upper bound under unknown error energy >= target, at fixed count."""
    if count < 1 or min(mean_upper, target, operator_upper) < 0:
        raise ValueError('Positive count and nonnegative scalar arguments required')
    if not all(math.isfinite(v) for v in (mean_upper, target, operator_upper)):
        raise ValueError('Finite scalar arguments required')
    if target == 0 or mean_upper >= target:
        return 0.
    if operator_upper == 0:
        return -math.inf
    b = target + 2 * operator_upper
    q = mean_upper / b
    divergence = (0. if q == 0 else q * (math.log(q) + math.log(b) - math.log(target)))
    # Avoid rounding p to one when L is small compared with the target.
    divergence += (1 - q) * (math.log1p(-q) + math.log(b) - math.log(2 * operator_upper))
    return min(0., -count * divergence)


def prices(shape, full_rows, accepted, gram_panels):
    """Optimistic full-K issue/program screen, not a hardware schedule proof."""
    m, k, n = shape; p = math.ceil(n / 128); kh = math.ceil(k / 128); kl = math.ceil(k / 256)
    scope = full_rows or m; groups = scope // m
    assert scope % m == 0
    preparation = 63 / scope
    query = (1 + gram_panels) / p
    base = kl / kh + query + preparation
    enabled = base < 1
    issue = np.where(accepted, base, 1 + base) if enabled else np.ones_like(accepted, dtype=float)
    bh, bl, bank = 2 * kh * 128 * 128 * p, 2 * kl * 256 * 128 * p, 2 * kh * 128 * 128
    dynamic = bank * gram_panels
    lower = ((np.where(accepted, bl - bh, bl) + bank) / groups + dynamic)
    upper = np.full(accepted.shape, (bl + bank) / groups + dynamic) if groups > 1 else lower
    program = np.stack((lower, upper), axis=-1) if enabled else np.zeros(accepted.shape + (2,))
    return issue, program, dict(enabled=enabled, all_accept_issue=base, preparation=preparation,
        gram_panels=gram_panels, direct_probe_panels=1, groups=groups,
        dynamic_gram_program_bytes=dynamic, static_probe_padded_program_bytes=bank,
        baseline_issues=m * kh * p, baseline_weight_bytes=bh, low_weight_bytes=bl,
        scope='Optimistic batched program scenarios; vector cost, ports and complete schedule unvalidated')
