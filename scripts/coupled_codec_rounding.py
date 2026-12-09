"""Finite marginal coupling and an explicitly sized, lossless byte-code container.

This is a numerical research prototype. Covariance algebra and stochastic
coupling are established methods; no inference-quality or energy guarantee is
implied. The budget below concerns the signed *activation* combination only.
"""

import numpy as np

from control_first_projection import fp8_levels
from paired_rounding_bounds import containing_scales, fp8_brackets


DENOMINATOR = 256
LEVELS = np.concatenate((-fp8_levels()[1:][::-1], fp8_levels()))


def finite_grid(source, *, shared):
    """Adjacent FP8 endpoints and half-up finite eight-bit probabilities.

    Source layout is [2, token, Kgroup, 256]. Scale/grid/policy must be chosen
    before fresh random words. Finite probabilities can introduce bias, shared
    by every stochastic control. This is not ideal unbiased stochastic rounding.
    """
    scale = containing_scales(source, shared=shared)
    lower, upper, probability, nearest = fp8_brackets(source, scale)
    ticks = np.floor(probability * DENOMINATOR + .5).astype(np.uint64)
    gap = LEVELS[upper] - LEVELS[lower]
    return dict(lower=lower, upper=upper, ticks=ticks, nearest=nearest,
                gap=gap, scale=scale)


def covariance_budget(ticks, gap):
    """Exact unweighted group ledger; reject domains outside the uint64 proof.

    A common pair of POT scales cancels from each group's budget. Nonzero
    unscaled FP8 gaps are powers of two. Their product's relative exponent
    range is at most 28. uint64 holds D times the full credit (<2**60).
    """
    if ticks.shape[0] != 2 or ticks.shape[-1] != 256 or gap.shape != ticks.shape:
        raise ValueError("two native K256 branches required")
    if np.any(ticks > DENOMINATOR) or np.any(gap < 0):
        raise ValueError("invalid probabilities or gaps")
    mantissa, exponent = np.frexp(gap)
    active = np.all(gap > 0, axis=0)
    if np.any((gap > 0) & (mantissa != .5)):
        raise ValueError("power-of-two gaps required")
    exponent = exponent[0] + exponent[1] - 2
    minimum = np.min(np.where(active, exponent, 1000), axis=-1, keepdims=True)
    shifts = np.where(active, exponent - minimum, 0)
    if np.any(shifts > 28) or np.any(shifts < 0):
        raise ValueError("relative FP8 product-gap exponent outside proved range")
    weights = np.where(active, np.left_shift(np.uint64(1), shifts.astype(np.uint64)), 0)
    first, second = ticks
    plus = np.minimum(first, second)
    minus = np.maximum(first.astype(np.int64) + second.astype(np.int64) - DENOMINATOR, 0).astype(np.uint64)
    credit = np.sum(weights * (DENOMINATOR * plus - first * second), axis=-1, dtype=np.uint64)
    assert np.all(credit < 2**52)
    return weights, plus, minus, credit


def policies(grid):
    """Common, equality-optimal, budgeted and sorted equal-profit oracle laws.

    R is the integer probability numerator of two upward decisions. The sorted
    control maximizes expected scalar equality within this restricted family;
    it does not optimize the variable-length codec. It is an offline ceiling,
    not a hardware implementation. Uniform credit spending needs no sorting.
    """
    weights, plus, minus, credit = covariance_budget(grid['ticks'], grid['gap'])
    low, high = grid['lower'], grid['upper']
    derivative = ((low[0] == low[1]).astype(np.int8)
                  - (low[0] == high[1]).astype(np.int8)
                  - (high[0] == low[1]).astype(np.int8)
                  + (high[0] == high[1]).astype(np.int8))
    eligible = derivative < 0
    # Ordered containing scalar intervals cannot have two crossed equalities.
    assert not np.any(derivative < -1)
    available = np.where(eligible, plus - minus, 0)
    loss = DENOMINATOR * np.sum(weights * available, axis=-1, dtype=np.uint64)
    ratio = np.full_like(credit, DENOMINATOR)
    np.floor_divide(DENOMINATOR * credit, loss, out=ratio, where=loss > 0)
    ratio = np.minimum(ratio, DENOMINATOR)
    decrement = ratio[..., None] * available // DENOMINATOR
    uniform = plus - decrement
    order = np.argsort(np.where(eligible, weights, np.uint64(2**63)), axis=-1, kind='stable')
    sorted_weights = np.take_along_axis(weights, order, axis=-1)
    sorted_available = np.take_along_axis(available, order, axis=-1)
    costs = DENOMINATOR * sorted_weights * sorted_available
    before = np.cumsum(costs, axis=-1, dtype=np.uint64) - costs
    remaining = credit[..., None] - np.minimum(credit[..., None], before)
    sorted_decrement = sorted_available.copy()
    unit_cost = DENOMINATOR * sorted_weights
    np.floor_divide(remaining, unit_cost, out=sorted_decrement, where=unit_cost > 0)
    sorted_decrement = np.minimum(sorted_decrement, sorted_available)
    oracle_decrement = np.zeros_like(plus)
    np.put_along_axis(oracle_decrement, order, sorted_decrement, axis=-1)
    result = dict(common=plus, equality=np.where(eligible, minus, plus),
                  budget=uniform, sorted_oracle=plus - oracle_decrement)
    for name in ('budget', 'sorted_oracle'):
        spent = DENOMINATOR * np.sum(weights * (plus - result[name]), axis=-1, dtype=np.uint64)
        assert np.all(spent <= credit)
    return result, dict(credit=credit, loss=loss, ratio=ratio,
                        eligible=np.sum(eligible, axis=-1).astype(np.uint16))


def sample_joint(ticks, both, random_words):
    """One uniform byte per pair, exact finite marginals, no rejection loop."""
    first, second = ticks
    lower = np.maximum(first.astype(np.int64) + second.astype(np.int64) - DENOMINATOR, 0)
    if np.any(both < lower) or np.any(both > np.minimum(first, second)):
        raise ValueError("infeasible coupling")
    if random_words.shape != first.shape or np.any(random_words >= DENOMINATOR) or np.any(random_words < 0):
        raise ValueError("one byte per coordinate required")
    return np.stack((random_words < first,
                     (random_words < both)
                     | ((random_words >= first) & (random_words < first + second - both))))


def native_bytes(indices):
    """Sorted FP8 value identities to actual E4M3FN bytes, canonical zero."""
    if np.any(indices < 0) or np.any(indices > 252):
        raise ValueError("finite E4M3FN index required")
    return np.where(indices >= 126, indices - 126, (126 - indices) | 128).astype(np.uint8)


def expected_metrics(source, grid, both=None):
    """Exact finite-law conditional means in float64 arithmetic.

    both=None denotes independent branches with two fresh random bytes. The
    integer ledger is the certificate; these float64 sums are diagnostics.
    No downstream nonlinear or receiver-weight quality is certified here.
    """
    p = grid['ticks'].astype(np.float64) / DENOMINATOR
    gap = grid['gap'] * grid['scale']
    mean_error = LEVELS[grid['lower']] * grid['scale'] + gap * p - source
    variance = gap**2 * p * (1 - p)
    risk = (-2 * mean_error[0] + 3 * mean_error[1])**2 + 4 * variance[0] + 9 * variance[1]
    r = p[0] * p[1] if both is None else both / DENOMINATOR
    risk -= 12 * gap[0] * gap[1] * (r - p[0] * p[1])
    joint = (1 - p[0] - p[1] + r, p[1] - r, p[0] - r, r)
    lo, hi = grid['lower'], grid['upper']
    equality = sum(mass * (a == b) for mass, a, b in zip(joint,
                   (lo[0], lo[0], hi[0], hi[0]), (lo[1], hi[1], lo[1], hi[1]), strict=True))
    return dict(sse=np.sum(risk, axis=-1), equal=np.sum(equality, axis=-1))


def _width_body(values, *, signed=False):
    """Sixteen-lane width groups: 4 header bits/group and packed value bits."""
    grouped = values.reshape(*values.shape[:-1], 16, 16).astype(np.int16)
    if signed:
        magnitude = np.where(grouped >= 0, grouped, -grouped - 1)
        largest = np.max(magnitude, axis=-1)
        width = np.where(np.any(grouped != 0, axis=-1),
                         np.floor(np.log2(np.maximum(largest, 1))).astype(np.int16) + 2, 0)
        # -1 and +0 need one signed bit, not two.
        width = np.where((largest == 0) & np.any(grouped != 0, axis=-1), 1, width)
    else:
        largest = np.max(grouped, axis=-1)
        width = np.where(largest > 0, np.floor(np.log2(np.maximum(largest, 1))).astype(np.int16) + 1, 0)
    return 8 + 2 * np.sum(width, axis=-1)


def container_bytes(codes):
    """Sized lossless byte codec with temporal and cross-branch controls.

    Not an executable encoder. Sources [2,128,Kgroup,256] retain natural token
    order. Modes: RAW, zero mask, grouped width, preceding-token COPY/XOR/
    signed delta; branch 1 also uses current branch 0 COPY/XOR/signed delta.
    Each stream uses 4 mode bits, plus one scale-exponent byte/branch/pair.
    Reset temporal references at 16-token cohorts. Planar 48-byte headers and
    bodies are separately rounded to 64-byte transactions *per cohort*.
    Scale exponents outside signed-byte range require another format.
    """
    if codes.ndim != 4 or codes.shape[0] != 2 or codes.shape[1] % 16 or codes.shape[-1] != 256:
        raise ValueError("paired K256 vectors in complete sixteen-token cohorts required")
    if codes.dtype != np.uint8:
        raise ValueError("native byte codes required")
    body = np.minimum(256, np.minimum(32 + np.count_nonzero(codes, axis=-1), _width_body(codes)))
    previous = np.roll(codes, 1, axis=1)
    temporal = np.minimum(np.where(np.all(codes == previous, axis=-1), 0, 256),
                          np.minimum(_width_body(codes ^ previous),
                                     _width_body(codes.astype(np.int16) - previous, signed=True)))
    temporal[:, ::16] = 256
    body = np.minimum(body, temporal)
    cross = np.minimum(32 + np.count_nonzero(codes[1] != codes[0], axis=-1),
                       np.minimum(_width_body(codes[1] ^ codes[0]),
                                  _width_body(codes[1].astype(np.int16) - codes[0], signed=True)))
    cross = np.where(np.all(codes[1] == codes[0], axis=-1), 0, cross)
    body[1] = np.minimum(body[1], cross)
    paired = np.sum(body, axis=0)
    cohort_body = paired.reshape(-1, 16, paired.shape[-1]).sum(axis=1)
    aligned_body = ((cohort_body + 63) // 64) * 64
    return dict(body=body.astype(np.uint16), cohort_body=cohort_body,
                aligned_bytes=aligned_body + 64, header_bytes=64)
