"""Audit signed group observations for archived relative projection error."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path

from archived_grn_fc2_credit import K, PROTOCOL, load, metrics, operands, quantize


GROUP = 64
DIVISORS = (64, 128, 256)
ISSUES = (3, 2, 3, 2)
SCALED = GROUP**2
OBSERVERS = ("norm_only", "uniform", "signed_weight")


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def matvec(matrix, vector):
    return tuple(dot(row, vector) for row in matrix)


def bilinear(matrix, left, right):
    return dot(left, matvec(matrix, right))


def sqrt_upper(value):
    value = Fraction(value)
    assert value >= 0
    product = value.numerator * value.denominator
    root = isqrt(product)
    return Fraction(root + (root * root < product), value.denominator)


@dataclass(frozen=True)
class Observer:
    signs: tuple
    static: tuple
    cross: tuple
    spectral_upper: Fraction
    spectral_floor: Fraction


def choose_signs(weights, family):
    if family == "norm_only":
        return ()
    directions = []
    for first in range(0, K, GROUP):
        if family == "uniform":
            directions.append((1,) * GROUP)
        else:
            local = [row[first:first + GROUP] for row in weights]
            leader = max(local, key=lambda row: dot(row, row))
            directions.append(tuple(1 if value >= 0 else -1 for value in leader))
    return tuple(directions)


def prepare(weights, offset, ww, family):
    signs = choose_signs(weights, family)
    images = [tuple(dot(row[g * GROUP:(g + 1) * GROUP], sign) for row in weights)
              for g, sign in enumerate(signs)]
    rows = tuple(zip(*images, strict=True)) if images else ((),) * len(weights)
    # D = 64 W (I - P) W^T, where P projects on 64-lane sign vectors.
    residual_gram = tuple(tuple(GROUP * base - dot(left, right) for base, right in zip(row, rows, strict=True))
                          for left, row in zip(rows, ww, strict=True))
    images.append(tuple(GROUP * value for value in offset))
    static = tuple(tuple(dot(left, right) for right in images) for left in images)
    residual_images = [matvec(residual_gram, image) for image in images]
    cross = tuple(tuple(dot(left, right) for right in residual_images) for left in images)
    max_row = max(sum(map(abs, row)) for row in residual_gram)
    trace = sum(row[i] for i, row in enumerate(residual_gram))
    upper = Fraction(min(max_row, trace), GROUP)
    seed = max(range(len(weights)), key=lambda i: residual_gram[i][i])
    vector = tuple(int(i == seed) for i in range(len(weights)))
    for _ in range(4):
        vector = matvec(residual_gram, vector)
    floor = Fraction(bilinear(residual_gram, vector, vector), GROUP * dot(vector, vector))
    assert 0 < floor <= upper
    return Observer(signs, static, cross, upper, floor)


def signed_sums(values, signs):
    return tuple(dot(values[g * GROUP:(g + 1) * GROUP], sign) for g, sign in enumerate(signs))


def scratch_bounds(observer, x, e, divisor, reference):
    scaled_error = tuple(divisor * value for value in e)
    x_proj = signed_sums(x, observer.signs)
    e_proj = signed_sums(scaled_error, observer.signs)
    x_tail = SCALED * dot(x, x) - GROUP * dot(x_proj, x_proj)
    e_tail = SCALED * dot(scaled_error, scaled_error) - GROUP * dot(e_proj, e_proj)
    cross_tail = SCALED * dot(x, scaled_error) - GROUP * dot(x_proj, e_proj)
    det = x_tail * e_tail - cross_tail**2
    assert min(x_tail, e_tail, det) >= 0
    x_coeff, e_coeff = (*x_proj, 1), (*e_proj, 0)
    x_known = bilinear(observer.static, x_coeff, x_coeff)
    e_known = bilinear(observer.static, e_coeff, e_coeff)
    cxx = bilinear(observer.cross, x_coeff, x_coeff)
    cee = bilinear(observer.cross, e_coeff, e_coeff)
    cxe = bilinear(observer.cross, x_coeff, e_coeff)
    det_c = cxx * cee - cxe**2
    assert min(cxx, cee, det_c) >= 0
    trace = e_tail * cee + x_tail * cxx - 2 * cross_tail * cxe
    # C^T C = (compressed quadratic form)/64. The x column has negative sign.
    assert trace >= 0
    cross_max = 2 * sqrt_upper((trace + 2 * sqrt_upper(det * det_c)) / GROUP)
    t = e_tail - x_tail
    positive = (t + sqrt_upper(t * t + 4 * det)) / 2
    uncoupled = e_known - x_known + observer.spectral_upper * positive
    numerator_floor = e_known + observer.spectral_floor * e_tail
    numerator_upper = (e_known + observer.spectral_upper * e_tail
                       + 2 * sqrt_upper(Fraction(e_tail * cee, GROUP)))
    return dict(relative=uncoupled + cross_max, unsafe_uncoupled=uncoupled,
                exact_reference=numerator_upper - SCALED * reference,
                numerator_floor=numerator_floor - SCALED * reference)


def compare_rows(rows, observer, divisor):
    costs = dict(exact=0, relative=0, unsafe_uncoupled=0, exact_reference=0)
    tested_narrow = exact_narrow = unsafe_false_accepts = floor_excludes = 0

    for reference, exacts, x, residuals in rows:
        accepted = {kind: [3] for kind in costs}
        for action in (1, 2, 3):
            bounds = scratch_bounds(observer, x, residuals[action], divisor, reference)
            realized = SCALED * (divisor**2 * exacts[action] - reference)
            assert realized <= min(bounds["relative"], bounds["exact_reference"])
            truths = dict(exact=realized <= 0, relative=bounds["relative"] <= 0,
                          unsafe_uncoupled=bounds["unsafe_uncoupled"] <= 0,
                          exact_reference=bounds["exact_reference"] <= 0)
            for name, value in truths.items():
                if value:
                    accepted[name].append(ISSUES[action])
            if ISSUES[action] == 2:
                tested_narrow += 1
                exact_narrow += truths["exact"]
                unsafe_false_accepts += truths["unsafe_uncoupled"] and not truths["exact"]
                floor_excludes += truths["exact"] and bounds["numerator_floor"] > 0
        for name, issues in accepted.items():
            costs[name] += min(issues)

    return dict(issues=costs, tested_issue_saving_actions=tested_narrow,
                exact_issue_saving_actions=exact_narrow,
                unsafe_false_accepts_on_saving_actions=unsafe_false_accepts,
                exact_accepts_excluded_by_numerator_relaxation_floor=floor_excludes)


def rows_with_residuals(weights, positions, offset):
    result = []
    for x in positions:
        q = quantize(x)
        delta = [a - b for a, b in zip(q, x, strict=True)]
        residuals = [tuple(value if mask & (1 << (i // 256)) else 0
                           for i, value in enumerate(delta)) for mask in range(4)]
        exact = metrics(weights, x, offset, {})
        assert exact["exact"] == [sum(dot(weight, e) ** 2 for weight in weights) for e in residuals]
        result.append((exact["reference"], exact["exact"], x, residuals))
    return result


def run():
    protocol = json.loads(PROTOCOL.read_text())
    positions = [position for cohort in protocol["spatial_cohorts"] for position in cohort]
    assert protocol["blocks"] == [0, 1, 2] and len(positions) == 12
    result = dict(issues_reference=108, rows=36, source_sha256={}, layers=[])
    for block in protocol["blocks"]:
        source = load(block, positions)
        result["source_sha256"].update(source[-1])
        weights, values, offset = operands(source)
        ww = tuple(tuple(dot(left, right) for right in weights) for left in weights)
        rows = rows_with_residuals(weights, values, offset)
        cases = {}
        for family in OBSERVERS:
            observer = prepare(weights, offset, ww, family)
            cases[family] = {str(d): compare_rows(rows, observer, d) for d in DIVISORS}
        result["layers"].append(dict(block=block, cases=cases))

    totals = {}
    for family in OBSERVERS:
        totals[family] = {}
        for divisor in DIVISORS:
            cases = [layer["cases"][family][str(divisor)] for layer in result["layers"]]
            total = {field: sum(case[field] for case in cases) for field in cases[0] if field != "issues"}
            total["issues"] = {name: sum(case["issues"][name] for case in cases) for name in cases[0]["issues"]}
            totals[family][str(divisor)] = total
    assert [totals["norm_only"][str(d)]["issues"]["exact"] for d in DIVISORS] == [80, 94, 108]
    result["totals"] = totals
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
