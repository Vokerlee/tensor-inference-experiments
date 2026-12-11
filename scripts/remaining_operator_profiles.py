"""Exact dyadic weight metadata for the not-yet-computed output operator.

Gram preparation is weight-only work, never an additional live activation
GEMM. The integer-domain proof certifies metadata, not FP64 norm decisions,
served device kernels, final task quality or physical energy.
"""

from fractions import Fraction
import math

import numpy as np


BUDGETS = (.005, .01, .02, .05)
ORDERS = ('natural', 'weight_only_gersh_greedy')
BOUNDS = ('gersh_exact', 'gersh_fp32_up', 'remaining_spectral_oracle')


def exact_integer_gram(weight, exponents):
    if weight.ndim != 2 or not np.isfinite(weight).all() or len(exponents) != math.ceil(weight.shape[1] / 256):
        raise ValueError('Finite W8 matrix and matching K256 scales required')
    emin = min(exponents)
    integer = np.ldexp(weight, -emin)
    if not np.all(integer == np.rint(integer)):
        raise ValueError('Common power-of-two scale must reconstruct exact integers')
    maximum = int(np.abs(integer).max())
    partial_bound = weight.shape[1] * maximum ** 2
    rowsum_bound = weight.shape[0] * partial_bound
    if partial_bound >= 2 ** 53 or rowsum_bound >= 2 ** 63:
        raise ValueError('Exact binary64 Gram/int64 row-sum domain not established')
    gram_float = integer @ integer.T
    gram = gram_float.astype('<i8')
    np.testing.assert_array_equal(gram_float, gram)
    return gram, dict(common_exponent=emin, maximum_integer_coefficient=maximum,
        binary64_partial_absolute_bound=partial_bound, int64_row_sum_absolute_bound=rowsum_bound,
        gram_entries=int(gram.size), preprocessing_gram_macs=int(weight.shape[0] ** 2 * weight.shape[1]))


def round_gamma32(integer, exponent):
    exact = Fraction(int(integer)) * Fraction(2) ** exponent
    with np.errstate(over='ignore', under='ignore'):
        result = np.float32(math.ldexp(float(integer), exponent))
    if not np.isfinite(result):
        raise ValueError('Finite FP32 descriptor not established')
    if Fraction.from_float(float(result)) < exact:
        result = np.nextafter(result, np.float32(np.inf))
    if not np.isfinite(result) or (result != 0 and result < np.finfo(np.float32).tiny):
        raise ValueError('This descriptor requires normal-or-zero FP32, not FTZ assumptions')
    assert Fraction.from_float(float(result)) >= exact
    return result


def weight_profiles(gram, emin, panel_width=128):
    if (gram.ndim != 2 or gram.shape[0] != gram.shape[1] or not len(gram)
            or gram.dtype.kind != 'i' or panel_width < 1 or not np.array_equal(gram, gram.T)):
        raise ValueError('Nonempty symmetric integer Gram and positive panel width required')
    outputs = len(gram); panels = math.ceil(outputs / panel_width)
    maximum = max(abs(int(gram.min())), abs(int(gram.max())))
    if maximum * outputs >= 2 ** 63 or panels > np.iinfo(np.int16).max:
        raise ValueError('Safe int64 sums and int16 panel descriptors required')
    absolute = np.abs(gram.astype(np.int64, copy=False))
    if int(absolute.sum(axis=1, dtype=np.int64).max()) >= 2 ** 53:
        raise ValueError('The exact binary64 gamma control requires row sums below2^53')
    by_panel = np.stack([absolute[:, start:start + panel_width].sum(axis=1, dtype=np.int64)
                         for start in range(0, outputs, panel_width)], axis=1)
    gamma_int = np.empty((2, panels + 1), dtype=np.int64)
    row_sums = np.zeros((2, panels + 1, outputs), dtype=np.int64)
    permutations = np.empty((2, panels), dtype=np.int16)
    spectral = np.zeros((2, panels + 1))
    for policy in range(2):
        remaining = list(range(panels)); mask = np.ones(outputs, dtype=bool)
        sums = absolute.sum(axis=1, dtype=np.int64)
        for prefix in range(panels + 1):
            row_sums[policy, prefix] = np.where(mask, sums, 0)
            gamma_int[policy, prefix] = int(sums[mask].max()) if mask.any() else 0
            if mask.any():
                values = np.linalg.eigvalsh(gram[np.ix_(mask, mask)].astype(float))
                spectral[policy, prefix] = math.ldexp(float(values[-1]), 2 * emin)
            if not remaining:
                break
            if policy == 0:
                chosen = remaining[0]
            else:
                candidates = []
                for block in remaining:
                    keep = mask.copy(); keep[block * panel_width:(block + 1) * panel_width] = False
                    next_value = int((sums - by_panel[:, block])[keep].max()) if keep.any() else 0
                    candidates.append((next_value, block))
                chosen = min(candidates)[1]
            permutations[policy, prefix] = chosen
            sums -= by_panel[:, chosen]
            mask[chosen * panel_width:(chosen + 1) * panel_width] = False
            remaining.remove(chosen)
    exact = np.ldexp(gamma_int.astype(float), 2 * emin)
    rounded = np.array([[round_gamma32(v, 2 * emin) for v in row] for row in gamma_int], dtype=np.float32)
    assert np.all(np.diff(gamma_int, axis=1) <= 0)
    assert np.all(spectral <= exact * (1 + 1e-12) + 1e-12)
    return dict(order=permutations, gamma_integer=gamma_int, remaining_rowsums=row_sums,
                gamma_exact=exact, gamma_fp32_up=rounded, spectral_oracle=spectral)


def certificates(error_panel, reference_panel, residual_squared, profiles):
    modes, panels = error_panel.shape
    raw = np.empty((modes, 2, 3, panels + 1)); best = np.empty_like(raw)
    lower = np.empty((2, panels + 1))
    for order, permutation in enumerate(profiles['order']):
        lower[order] = np.r_[0., np.cumsum(reference_panel[permutation])]
        observed = np.c_[np.zeros(modes), np.cumsum(error_panel[:, permutation], axis=1)]
        for bound, name in enumerate(('gamma_exact', 'gamma_fp32_up', 'spectral_oracle')):
            raw[:, order, bound] = observed + residual_squared.sum(axis=1)[:, None] * profiles[name][order]
            # Every previous prefix bound concerned the same fixed full error.
            best[:, order, bound] = np.minimum.accumulate(raw[:, order, bound], axis=-1)
    accepted = np.empty((modes, 2, 3, 4, 2, panels + 1), dtype=bool)
    for b, tolerance in enumerate(BUDGETS):
        for denominator in range(2):
            y = lower if denominator == 0 else np.full_like(lower, reference_panel.sum())
            accepted[:, :, :, b, denominator] = (y[None, :, None] > 0) & (best <= tolerance ** 2 * y[None, :, None])
    assert np.all(np.diff(best, axis=-1) <= 0)
    return dict(raw_error_upper=raw, running_error_upper=best, reference_lower=lower, accepted_by_prefix=accepted)


def first_certificate_controller(accepted, enabled, fixed_prices):
    """Stop at first admissible profitable prefix, otherwise at fixed cutoff.

    At least one query is required in supported geometry, including the
    free-denominator diagnostic. This is a causal rule, not a best-price oracle. A common
    weight-only panel order gives nested group prefixes; at most two formats
    visit any panel. Unknown-group program bounds inherit that declared trace.
    """
    panels = len(enabled)
    eligible = np.r_[False, enabled]
    valid = accepted & eligible
    found = valid.any(axis=-1)
    cutoff = int(np.flatnonzero(enabled)[-1] + 1) if enabled.any() else 0
    prefix = np.where(found, valid.argmax(axis=-1), cutoff)
    index = np.maximum(0, prefix - 1)
    price = np.take_along_axis(fixed_prices, index[..., None], axis=-1)[..., 0]
    if cutoff == 0:
        price = np.ones_like(price)
    return dict(first_accepted=found, queried_panels=prefix, issue_cost=price)
