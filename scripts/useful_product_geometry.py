"""Exact source residual geometry for ordinary-product witness diagnostics.

This computes an optimistic research ceiling, not a native inference policy.
An extra key represents an uncorrected completed product under fixed weights.
"""

from fractions import Fraction as F


def bf16_term(word):
    if not 0 <= word <= 65535 or (word >> 7) & 255 == 255:
        raise ValueError("a finite BF16 word is required")
    exponent, mantissa = (word >> 7) & 255, word & 127
    coefficient = (128 if exponent else 0) + mantissa
    return (-coefficient if word & 32768 else coefficient), (exponent or 1) - 134


def nearest_code(value, step, maximum):
    """Integer-domain ties-to-even, rejecting clipping and malformed grids."""
    if step <= 0 or maximum <= 0:
        raise ValueError("positive grid and code range required")
    quotient, remainder = divmod(abs(value), step)
    quotient += 2 * remainder > step or (2 * remainder == step and quotient % 2)
    if quotient > maximum:
        raise ValueError("saved grid would clip")
    return -quotient if value < 0 else quotient


def fit_baseline(k, ee, qq, eq, se, sq):
    """Return raw, current-key and constant/current-key residuals in unit²."""
    if k <= 0:
        raise ValueError("nonempty source required")
    raw = F(ee)
    current = raw - F(eq * eq, qq) if qq else raw
    qvar = F(qq) - F(sq * sq, k)
    evar = raw - F(se * se, k)
    covariance = F(eq) - F(se * sq, k)
    if qvar < 0 or (qvar == 0 and covariance):
        raise ValueError("invalid source moments")
    affine = evar - covariance * covariance / qvar if qvar else evar
    if not 0 <= affine <= current <= raw:
        raise ValueError("invalid residual geometry")
    return dict(raw=raw, current=current, affine=affine,
                qvar=qvar, covariance=covariance)


def fit_extra(base, k, vv, qv, ev, sv, se, sq):
    """Residualize one old key against both strong baseline directions."""
    denominator = F(vv) - F(sv * sv, k)
    numerator = F(ev) - F(se * sv, k)
    qcovariance = F(qv) - F(sq * sv, k)
    if base["qvar"]:
        denominator -= qcovariance * qcovariance / base["qvar"]
        numerator -= base["covariance"] * qcovariance / base["qvar"]
    if denominator < 0 or (denominator == 0 and numerator):
        raise ValueError("invalid additional-key geometry")
    coefficient = numerator / denominator if denominator else F()
    energy = base["affine"] - numerator * coefficient
    if not 0 <= energy <= base["affine"]:
        raise ValueError("invalid projected residual")
    return energy, coefficient, denominator


def select_key(candidates, row, lag, baseline):
    """Captured-order availability scenario; no physical latency assertion."""
    if lag < 1 or row < 0 or len(candidates) != row:
        raise ValueError("strictly past ordered candidates required")
    last = row - lag
    if last < 0:
        return dict(latest_key=None, best_key=None, latest=baseline, best=baseline)
    best = min(range(last + 1), key=lambda j: (candidates[j], j))
    return dict(latest_key=last, best_key=best,
                latest=candidates[last], best=candidates[best])
