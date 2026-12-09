"""Exact finite five-product catalogue for two overlapping three-tap outputs.

Source and weight forms use ternary coefficients with L1 norm at most two.
Output forms are nonzero ternary pairs. Hyperplane grouping and rational
elimination enumerate this normalized class; this is not an unrestricted
classification or a priority claim for the resulting identities.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import gcd

TARGET = (
    (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0),
    (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1),
)


def canonical(values):
    first = next(value for value in values if value)
    return tuple(value if first > 0 else -value for value in values)


def solve(columns):
    """Solve four right-hand sides exactly, requiring five independent columns."""
    matrix = [[Fraction(column[row]) for column in columns]
              + [Fraction(value) for value in TARGET[row]] for row in range(6)]
    for pivot in range(5):
        candidate = next((row for row in range(pivot, 6) if matrix[row][pivot]), None)
        if candidate is None:
            return None
        matrix[pivot], matrix[candidate] = matrix[candidate], matrix[pivot]
        divisor = matrix[pivot][pivot]
        matrix[pivot] = [value / divisor for value in matrix[pivot]]
        for row in range(6):
            if row == pivot or not matrix[row][pivot]:
                continue
            multiplier = matrix[row][pivot]
            matrix[row] = [left - multiplier * right
                           for left, right in zip(matrix[row], matrix[pivot], strict=True)]
    if any(matrix[5][5:]):
        return None
    result = [row[5:] for row in matrix[:5]]
    if any(any(value.denominator != 1 or abs(value) > 1 for value in row)
           or not 1 <= sum(map(abs, row)) <= 2 for row in result):
        return None
    return [tuple(map(int, row)) for row in result]


def signature(terms):
    normalized = []
    for source, weight, output in terms:
        sign = (1 if next(value for value in weight if value) > 0 else -1)
        sign *= (1 if next(value for value in output if value) > 0 else -1)
        normalized.append((tuple(sign * value for value in source),
                           canonical(weight), canonical(output)))
    return tuple(sorted(normalized))


def reference_signatures():
    """Both signs/orientations of the existing five-product controls."""
    source = [tuple(int(i == j) for j in range(4)) for i in range(4)]
    kernel = [tuple(int(i == j) for j in range(3)) for i in range(3)]

    def combine(first, second, scale):
        return tuple(a + scale * b for a, b in zip(first, second, strict=True))

    controls = {}
    for sign in (-1, 1):
        for mirror in (False, True):
            a, b, c, d = source[::-1] if mirror else source
            u, v, w = kernel[::-1] if mirror else kernel
            zero, one = ((0, 1), (1, 0)) if mirror else ((1, 0), (0, 1))
            shared_output = combine(one, zero, sign)
            controls[f"old-{sign}-{mirror}"] = signature([
                (combine(a, b, -sign), u, zero),
                (combine(c, b, -sign), v, one),
                (b, combine(u, v, sign), shared_output),
                (c, w, zero), (d, w, one),
            ])
        a, b, c, d = source
        u, v, w = kernel
        controls[f"center-{sign}"] = signature([
            (a, u, (1, 0)), (combine(b, c, sign), v, (1, sign)),
            (c, combine(w, v, -sign), (1, 0)),
            (b, combine(u, v, -sign), (0, 1)), (d, w, (0, 1)),
        ])
    return controls


def generate():
    outputs = sorted({canonical(values) for values in product((-1, 0, 1), repeat=2) if any(values)})
    weights = sorted({canonical(values) for values in product((-1, 0, 1), repeat=3)
                      if 1 <= sum(map(abs, values)) <= 2})
    candidates, hankel, groups = [], [], defaultdict(list)
    for output, weight in product(outputs, weights):
        matrix = tuple(left * right for left in output for right in weight)
        first, second = matrix[1] - matrix[3], matrix[2] - matrix[4]
        index = len(candidates)
        candidates.append(dict(output=output, weight=weight, matrix=matrix))
        if first == second == 0:
            hankel.append(index)
        else:
            divisor = gcd(abs(first), abs(second))
            groups[canonical((second // divisor, -first // divisor))].append(index)
    catalogue, statistics = {}, []
    for normal, outside in sorted(groups.items()):
        pool = sorted(hankel + outside)
        tested, accepted = 0, 0
        for selected in combinations(pool, 5):
            tested += 1
            sources = solve([candidates[index]["matrix"] for index in selected])
            if sources is None:
                continue
            terms = [(source, candidates[index]["weight"], candidates[index]["output"])
                     for index, source in zip(selected, sources, strict=True)]
            key = signature(terms)
            if key in catalogue:
                raise ArithmeticError("duplicate normalized decomposition")
            source_forms = {canonical(source) for source, _, _ in terms}
            banks = {weight for _, weight, _ in terms}
            catalogue[key] = dict(
                normal=normal, terms=[dict(source=s, weight=w, output=p) for s, w, p in terms],
                mixed_sources=sum(sum(value != 0 for value in source) > 1 for source, _, _ in terms),
                mixed_weights=sum(sum(value != 0 for value in weight) > 1 for _, weight, _ in terms),
                output_weight_growth=[sum(abs(output[o]) * sum(map(abs, weight))
                                          for _, weight, output in terms) for o in range(2)],
                unique_source_forms=sorted(source_forms), weight_banks=sorted(banks),
                source_additions_per_lane=sum(sum(value != 0 for value in form) - 1 for form in source_forms),
                output_contributions=sum(sum(map(abs, output)) for _, _, output in terms),
            )
            accepted += 1
        statistics.append(dict(normal=normal, candidate_matrices=len(pool), combinations=tested, accepted=accepted))
    controls = reference_signatures()
    if len(set(controls.values())) != 6 or not all(value in catalogue for value in controls.values()):
        raise ArithmeticError("reference realizations missing from the generated class")
    for name, value in controls.items():
        catalogue[value]["previous_name"] = name
    histogram = Counter((row["mixed_sources"], row["mixed_weights"]) for row in catalogue.values())
    return dict(
        schema=1, status="complete",
        class_definition=dict(source_coefficients=[-1, 0, 1], source_l1_at_most=2,
                              weight_coefficients=[-1, 0, 1], weight_l1_at_most=2,
                              output_coefficients=[-1, 0, 1], products=5),
        candidate_product_matrices=len(candidates), hankel_product_matrices=len(hankel),
        hyperplane_groups=statistics, algorithms=list(catalogue.values()),
        mixed_form_histogram={str(key): value for key, value in sorted(histogram.items())},
        known_algorithms=len(controls), additional_algorithms=len(catalogue) - len(controls),
        limits=["Finite normalized ternary coefficient class, not all bilinear algorithms.",
                "Coefficient identities do not establish numerical, hardware or priority claims.",
                "Source additions and output contributions are algebraic counts, not physical memory transactions."],
    )
