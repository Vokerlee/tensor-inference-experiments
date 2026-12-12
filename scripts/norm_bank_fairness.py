"""Prepared two/three-norm comparators with explicit source and table budgets.

This reuses existing dyadic norm grouping. It introduces no new observer
algorithm and measures no hardware energy. All table entries are upward FP32
norm words, not reconstructed exact real norms.
"""

import numpy as np

from norm_summary_native import INF, TWO, envelope, ratio_cell, require_word, units149
from prefix_pilot_arrays import upper_words


def prepare_bank(norm_words):
    raw = np.asarray(norm_words)
    if raw.dtype.kind not in "iu" or np.any(raw < 0) or np.any(raw >= INF):
        raise ValueError("finite positive FP32 words must be provided as integers")
    norms = raw.astype(np.uint32)
    if norms.ndim != 2 or norms.shape[0] < 1 or norms.shape[1] != 3:
        raise ValueError("a nonempty three-coordinate receiving norm bank is required")
    columns = norms.tolist()
    for column in columns:
        for word in column:
            require_word(word)
        if any(column) and not all(column):
            raise ValueError("zero norm coordinates must be jointly zero")
    two = {}
    for index, (d, m, _) in enumerate(columns):
        if d:
            key = ratio_cell(units149(d), units149(m))
            two.setdefault(key, []).append(index)
    groups2 = [dict(cell=[cell], members=members,
                    maxima=[max(columns[index][i] for index in members) for i in range(2)])
               for cell, members in sorted(two.items())]
    existing = envelope([0x3F800000] * 3, columns)
    groups3 = [{key: group[key] for key in ("cell", "members", "maxima")}
               for group in existing["groups"]]
    return dict(columns=int(norms.shape[0]), global_two_maxima=norms[:, :2].max(axis=0).tolist(),
                groups2=groups2, groups3=groups3,
                scalar_fields=dict(R2=2, T2=2 * len(columns), G2=2 * len(groups2),
                                   T3=3 * len(columns), G3=3 * len(groups3), prefix=15),
                field_budget_excludes="headers, cell indices, alignment, preparation and table service")


def upward_products(left, right):
    left = np.asarray(left, dtype=np.uint32)
    right = np.asarray(right, dtype=np.uint32)
    if np.any(left >= INF) or np.any(right >= INF):
        raise ValueError("finite positive FP32 multiplicands required")
    # Every finite FP32 pair has an exact product in binary64, even at the
    # extreme exponents. Only this multiplication, not a sum, uses binary64.
    return upper_words(left.view(np.float32).astype(np.float64) * right.view(np.float32).astype(np.float64))


def query_bank(coefficients, maxima):
    coefficients = np.asarray(coefficients, dtype=np.uint32)
    maxima = np.asarray(maxima, dtype=np.uint32)
    if coefficients.ndim != 2 or coefficients.shape[1] not in (2, 3):
        raise ValueError("rows of two or three source coefficients required")
    if not maxima.size:
        return np.zeros(coefficients.shape[0], dtype=np.uint32)
    if maxima.ndim != 2 or maxima.shape[1] != coefficients.shape[1]:
        raise ValueError("source coordinates and prepared maxima do not match")
    bound = None
    for coordinate in range(coefficients.shape[1]):
        products = upward_products(coefficients[:, coordinate, None], maxima[None, :, coordinate])
        bound = products if bound is None else np.minimum(bound, products)
    return bound.max(axis=1)


def evaluate_bank(coefficients, norm_words, bank):
    coefficients = np.asarray(coefficients, dtype=np.uint32)
    norms = np.asarray(norm_words, dtype=np.uint32)
    return dict(R2=query_bank(coefficients[:, :2], [bank["global_two_maxima"]]),
                T2=query_bank(coefficients[:, :2], norms[:, :2]),
                G2=query_bank(coefficients[:, :2], [group["maxima"] for group in bank["groups2"]]),
                T3=query_bank(coefficients, norms),
                G3=query_bank(coefficients, [group["maxima"] for group in bank["groups3"]]))


def ratio_summary(numerator, denominator):
    a = numerator.view(np.float32).astype(np.float64).ravel()
    b = denominator.view(np.float32).astype(np.float64).ravel()
    ordinary = (b > 0) & np.isfinite(a) & np.isfinite(b)
    ratio = a[ordinary] / b[ordinary]
    quantiles = None if not ratio.size else dict(zip(("min", "median", "p90", "max"),
                                                     map(float, np.quantile(ratio, [0, .5, .9, 1]))))
    return dict(cases=int(a.size), finite_positive_denominator_cases=int(ratio.size),
                numerator_zero=int((a == 0).sum()), denominator_zero=int((b == 0).sum()),
                numerator_infinite=int(np.isinf(a).sum()), denominator_infinite=int(np.isinf(b).sum()),
                quantiles=quantiles)


def comparisons(methods):
    result = dict(pairwise=[], zero_counts={}, infinite_counts={}, doubled_full_bounds={})
    for name, words in methods.items():
        result["zero_counts"][name] = int((words == 0).sum())
        result["infinite_counts"][name] = int((words == INF).sum())
    names = sorted(methods)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            a, b = methods[left], methods[right]
            result["pairwise"].append(dict(numerator=left, denominator=right,
                below=int((a < b).sum()), equal=int((a == b).sum()), above=int((a > b).sum()),
                ratio=ratio_summary(a, b)))
    for full, grouped in (("T2", "G2"), ("T3", "G3")):
        doubled = upward_products(np.uint32(TWO), methods[full]) if not np.any(methods[full] == INF) else None
        if doubled is None:
            # Infinity is a retained safe but vacuous bound, never reinterpreted
            # as a finite multiplicative approximation.
            finite = methods[full] < INF
            doubled = np.full(methods[full].shape, INF, dtype=np.uint32)
            doubled[finite] = upward_products(np.uint32(TWO), methods[full][finite])
        result["doubled_full_bounds"][full] = dict(
            finite_headroom=int((doubled < INF).sum()), vacuous=int((doubled == INF).sum()),
            grouped_above_doubled=int((methods[grouped] > doubled).sum()))
    return result
