"""Support bounds for nearest-even cells and shared signed residual sums."""

import numpy as np

from contrast_operand_lowering import cover


def signed_cell(raw, encoded, bits, spans, signs, use_peak):
    """Derive integer residual intervals from visible codes, strides and optional peaks."""
    lower, upper = [], []
    for first, last in spans:
        stride = 1 << cover(raw[first:last], bits)
        peak = max(map(abs, raw[first:last])) if use_peak else None
        for code, sign in zip(encoded[first:last], signs[first:last], strict=True):
            # At an exact half-step, an odd code loses both endpoints.
            radius = (stride // 2 - (code // stride) % 2) if stride > 1 else 0
            lo, hi = -radius, radius
            if peak is not None:
                lo, hi = max(lo, code-peak), min(hi, code+peak)
            assert lo <= hi
            a, b = int(sign)*lo, int(sign)*hi
            lower.append(min(a, b))
            upper.append(max(a, b))
    return np.asarray(lower, dtype=object), np.asarray(upper, dtype=object)


def grouped_box_max(coefficients, lower, upper, groups, order):
    """Maximize a direction over lane boxes subject to zero sums in each group."""
    value = float(coefficients @ lower)
    for group, ordered in zip(groups, order, strict=True):
        remainder = -np.sum(lower[list(group)])
        capacity = upper[ordered] - lower[ordered]
        filled = np.minimum(capacity, np.maximum(0., remainder - (np.cumsum(capacity)-capacity)))
        value += float(coefficients[ordered] @ filled)
    return value


def cell_direction_dual(axis, lower, upper, labels, groups):
    """Bound a direction over box, group sums and one unit energy budget.

    The multiplier search only proposes points for the dual formula.
    All sampled dual values remain upper bounds in real arithmetic.
    """
    descending = [np.asarray(group)[np.argsort(-axis[list(group)], kind="stable")] for group in groups]
    best = min(float(np.linalg.norm(axis)), grouped_box_max(axis, lower, upper, groups, descending))
    if best <= 0.:
        return best
    labels = np.asarray(labels)
    count = len(groups)
    rho = max(1e-14, float(np.linalg.norm(axis)) / 2)
    # Diagonal energy multiplier without group equality. Use the resulting
    # scale as a proposal for the more informative grouped dual.
    lo, hi = 0., rho
    for _ in range(24):
        mid = (lo + hi) / 2
        fill = np.clip(axis / (2 * mid), lower, upper)
        if fill @ fill > 1.:
            lo = mid
        else:
            hi = mid
    for multiplier in (rho, max(hi, 1e-12), max(hi / 2, 1e-12)):
        left, right = np.full(count, np.inf), np.full(count, -np.inf)
        np.minimum.at(left, labels, axis - 2*multiplier*upper)
        np.maximum.at(right, labels, axis - 2*multiplier*lower)
        for _ in range(20):
            offset = (left + right) / 2
            fill = np.clip((axis-offset[labels]) / (2*multiplier), lower, upper)
            group_sums = np.bincount(labels, weights=fill, minlength=count)
            left = np.where(group_sums > 0, offset, left)
            right = np.where(group_sums > 0, right, offset)
        linear = axis - ((left + right) / 2)[labels]
        fill = np.clip(linear / (2*multiplier), lower, upper)
        best = min(best, float(multiplier + linear @ fill - multiplier * (fill @ fill)))
    return best


def intervals(axes, lower, upper, groups, labels):
    """Enclose both signs of the admitted spectral head using identical cells."""
    simple, joint = [], []
    for axis in axes:
        left_order = [np.asarray(group)[np.argsort(axis[list(group)], kind="stable")] for group in groups]
        right_order = [np.asarray(group)[np.argsort(-axis[list(group)], kind="stable")] for group in groups]
        lo = max(-1., -grouped_box_max(-axis, lower, upper, groups, left_order))
        hi = min(1., grouped_box_max(axis, lower, upper, groups, right_order))
        simple.append((lo, hi))
        joint.append((max(lo, -cell_direction_dual(-axis, lower, upper, labels, groups)),
                      min(hi, cell_direction_dual(axis, lower, upper, labels, groups))))
    return np.asarray(simple), np.asarray(joint)
