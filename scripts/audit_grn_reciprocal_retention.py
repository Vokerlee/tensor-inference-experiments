"""Audit retained ConvNeXt projection formats under live reciprocal bounds."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from itertools import product
import json
from math import ceil, fsum
from pathlib import Path

from archived_grn_fc2_credit import GRID, K, SPATIAL, units
from audit_grn_joint_projection_state import dot, narrow_integer, partials, represented_norms, round_binary
from grn_signed_statistic_update import EPS, POSITIONS, root, source_data
from partial_gram_contrast import nearest_integer, rounded_word


PIVOTS = 1 << 20
ROUND_REL = F(1, 1 << 24)
ROUND_ABS = F(1, GRID)
DENOMINATORS = (64, 128, 256, 512)
RELATIVE_DENOMINATORS = (128, 256)
TIER_NAMES = ("prefix", "energy", "extrema", "group32", "complete")
HEADS = (128, 256)
COHORT = 8
PICKS = tuple(sorted(set(POSITIONS) | {i*(SPATIAL - 1)//51 for i in range(52)}))
FORMATS = (("bf16", "bf16"), ("bf16", "int8"), ("bf16", "int6"), ("bf16", "int4"),
           ("bf16", "zero"), ("int8", "int8"), ("int8", "int4"), ("int8", "zero"))


def rounded_sum_bounds(energy, unit, extrema):
    count = len(energy)
    total = sum(energy)
    low = root(total, unit)[0]
    high = root(count * total, unit)[1]
    if extrema:
        minimum, maximum = min(energy), max(energy)
        if maximum:
            floor, ceiling = root(minimum, unit)
            chord = count * floor + (total - count * minimum) * unit**2 / (ceiling + root(maximum, unit)[1])
            low = max(low, chord)
    return max(0, low*(1 - ROUND_REL) - count*ROUND_ABS), high*(1 + ROUND_REL) + count*ROUND_ABS


def reciprocal_bounds(head, unit, norms, energy):
    active = sum(norms[:head])
    suffix = energy[head:]

    def inverse(bounds):
        lo, hi = bounds
        return 1 / ((active + hi)/K + EPS), 1 / ((active + lo)/K + EPS)

    answer = {"prefix": (F(0), 1/(active/K + EPS))}
    for label, bounds in (("energy", rounded_sum_bounds(suffix, unit, False)),
                          ("extrema", rounded_sum_bounds(suffix, unit, True)),
                          ("group32", tuple(map(sum, zip(*(rounded_sum_bounds(suffix[i:i+32], unit, True)
                                                          for i in range(0, len(suffix), 32)), strict=True))))):
        lo, hi = inverse(bounds)
        old_lo, old_hi = next(reversed(answer.values()))
        answer[label] = max(lo, old_lo), min(hi, old_hi)
    final = 1 / (sum(norms)/K + EPS)
    answer["complete"] = final, final
    assert all(lo <= final <= hi for lo, hi in answer.values())
    return answer, final


def gram(first, second):
    return dot(first, first), dot(first, second), dot(second, second)


def squared_error(stat, delta):
    aa, ab, bb = stat
    return aa + delta * (2 * ab + delta * bb)


def square_limit(stat, interval, pivot):
    return max(squared_error(stat, r-pivot) for r in interval)


def quadratic_max(stat, interval):
    _, linear, curvature = stat
    lo, hi = interval
    bound = max(squared_error(stat, lo), squared_error(stat, hi))
    if curvature < 0:
        stationary = F(-linear) / curvature
        if lo < stationary < hi:
            bound = max(bound, squared_error(stat, stationary))
    return bound


def uncenter(stat, pivot):
    aa, ab, bb = stat
    return aa - 2*ab*pivot + bb*pivot**2, ab-bb*pivot, bb


def triangle_allows(stat, interval, pivot, budget):
    aa, _, bb = stat
    bb *= max(abs(r-pivot) for r in interval)**2
    balance = budget - aa - bb
    return balance >= 0 and balance*balance >= 4*aa*bb


def storage(name, lanes):
    if name == "zero":
        return 0
    if name == "bf16":
        return 2 * lanes
    count = ceil(lanes * int(name.removeprefix("int")) / 8) + 2
    return 16 * ceil(count / 16)


def quantize(name, values, unit):
    if name == "zero":
        return [0] * len(values)
    if name == "bf16":
        return [round_binary(value, unit, 8) for value in values]
    return narrow_integer(values, int(name.removeprefix("int")))


def difference(a, b):
    return [x-y for x, y in zip(a, b, strict=True)]


def component_candidates(base, slope, unit, pivot):
    anchor = [u + v*pivot//PIVOTS for u, v in zip(base, slope, strict=True)]
    assert all(v % PIVOTS == 0 for v in slope)
    encoded = {name: difference(quantize(name, anchor, unit), anchor) for name, _ in FORMATS}
    slopes = {name: difference(quantize(name, slope, unit), slope) for _, name in FORMATS}
    return [(f"{a}+{b}", storage(a, 128) + storage(b, 128), gram(encoded[a], slopes[b]), F(pivot, PIVOTS))
            for a, b in FORMATS]


def evaluate_row(pick, head, values, unit, weights, coefficients, offsets, intervals, actual, budgets, relative,
                 cohorts):
    full_x = values[pick*K:(pick+1)*K]
    columns = range(head)
    base, slope = partials(weights, coefficients, full_x, columns)
    combined_unit = unit / (GRID**2 * PIVOTS)
    base = [v * GRID * PIVOTS for v in base]
    slope = [v * PIVOTS for v in slope]
    reference = gram(base, slope)
    base_sq = reference[0]
    full_base, full_slope = partials(weights, coefficients, full_x, range(K))
    out = [(u * GRID + actual * v) * PIVOTS + F(w, GRID**2)/combined_unit
           for u, v, w in zip(full_base, full_slope, offsets, strict=True)]
    full_sq = fsum(float(v * combined_unit)**2 for v in out)
    raw_bytes = head * 2
    alternatives = [("raw-bf16", raw_bytes, (0, 0, 0), F(0))]
    for size in (4, 8):
        name = f"int{size}"
        x = narrow_integer(full_x[:head], size)
        qb, qs = partials(weights, coefficients, x, columns)
        e0 = difference([u*GRID*PIVOTS for u in qb], base)
        e1 = difference([v*PIVOTS for v in qs], slope)
        alternatives.append((f"raw-{name}", storage(name, head), gram(e0, e1), F(0)))
    uncentered = component_candidates(base, slope, combined_unit, 0)
    prefix_fixed = nearest_integer(sum(intervals["prefix"]) * PIVOTS / 2)
    best_states = {}
    trajectories = {}
    for tier, interval in intervals.items():
        pivot = nearest_integer(sum(interval) * PIVOTS / 2)
        for basis in ("uncentered", "fixed-pivot", "adaptive-pivot"):
            center = 0 if basis == "uncentered" else prefix_fixed if basis == "fixed-pivot" else pivot
            if center not in best_states:
                best_states[center] = uncentered if center == 0 else component_candidates(base, slope, combined_unit, center)
            candidate = alternatives + best_states[center]
            ranked = sorted((size, square_limit(stat, interval, anchor), name, stat, anchor)
                            for name, size, stat, anchor in candidate)
            for divisor in DENOMINATORS:
                budget = F(base_sq, divisor**2)
                chosen = next(row for row in ranked if row[1] <= budget)
                by_triangle = next(row for row in ranked if triangle_allows(row[3], interval, row[4], budget))
                size, bound, name, stat, anchor = chosen
                assert size <= by_triangle[0] and squared_error(stat, actual-anchor) <= bound
                error = float(squared_error(stat, actual-anchor) * combined_unit**2)
                budgets[tier, basis, divisor].add(name, size, by_triangle[0], error, full_sq, raw_bytes)
                if basis == "adaptive-pivot" and (tier, divisor) in cohorts:
                    alternate = next((row for row in ranked if row[0] < size and row[1] <= 4*budget), None)
                    states = (chosen,) if alternate is None else (chosen, alternate)
                    options = [(row[0], *(squared_error(row[3], r-row[4]) for r in interval)) for row in states]
                    cohorts[tier, divisor].append((budget, options))
                if basis == "fixed-pivot":
                    key = (basis, divisor)
                    assert size <= trajectories.get(key, raw_bytes)
                    trajectories[key] = size
                if tier != "complete":
                    available = {name for _, bound, name, _, _ in ranked if bound <= budget}
                    earlier = trajectories.get((basis, divisor, "menu"), set())
                    if basis == "fixed-pivot":
                        assert earlier <= available
                    trajectories[basis, divisor, "menu"] = available
            if basis == "fixed-pivot":
                for divisor in RELATIVE_DENOMINATORS:
                    relative_record(ranked, reference, interval, actual, divisor, relative[tier, divisor])


def relative_record(ranked, reference, interval, actual, divisor, tally):
    minimum = -quadratic_max(tuple(-value for value in reference), interval)
    assert minimum > 0
    factor = divisor**2
    selected = separate = None
    for size, limit, name, stat, anchor in ranked:
        comp = tuple(factor*a-b for a, b in zip(uncenter(stat, anchor), reference, strict=True))
        exact = quadratic_max(comp, interval) <= 0
        endpoint = max(squared_error(comp, r) for r in interval) <= 0
        marginal = factor*limit <= minimum
        assert not marginal or exact
        if endpoint and not exact:
            tally["endpoint_false_admits"] += 1
        if exact and selected is None:
            assert squared_error(comp, actual) <= 0
            selected = size
            tally[name] += 1
        if marginal and separate is None:
            separate = size
    assert selected is not None and separate is not None
    tally["retained_bytes"] += selected
    tally["separate_bounds_bytes"] += separate
    tally["stronger_than_separate"] += selected < separate


def joint_capacity(rows):
    """Choose between the declared two candidates per row exactly."""
    budget = sum(limit for limit, _ in rows)
    alternatives = [options for _, options in rows]
    original = sum(options[0][0] for options in alternatives)
    independent = shared = original
    for settings in product(*alternatives):
        size = sum(b for b, _, _ in settings)
        if size >= independent and size >= shared:
            continue
        left = sum(lo for _, lo, _ in settings)
        right = sum(hi for _, _, hi in settings)
        if max(left, right) <= budget:
            shared = min(shared, size)
        if sum(max(lo, hi) for _, lo, hi in settings) <= budget:
            independent = min(independent, size)
    assert shared <= independent <= original
    return original, independent, shared


def summarize_cohorts(cohorts):
    result = {}
    for key, rows in cohorts.items():
        counts = Counter()
        for first in range(0, len(rows), COHORT):
            batch = rows[first:first+COHORT]
            row_wise, independent, common = joint_capacity(batch)
            counts.update({"cohorts": 1, "rows": len(batch), "row_wise_bytes": row_wise,
                           "independent_bytes": independent, "common_bytes": common,
                           "improves_over_rows": common < row_wise,
                           "improves_over_independent": common < independent})
        result["/".join(map(str, key))] = counts
    return result


class RowSummary:
    def __init__(self):
        self.formats = Counter()
        self.data = Counter()
        self.error = []
        self.reference = []

    def add(self, name, size, triangle_size, error, reference, fallback_size):
        self.formats[name] += 1
        self.data["rows"] += 1
        self.data["retained_bytes"] += size
        self.data["triangle_bytes"] += triangle_size
        self.data["stronger_than_triangle"] += size < triangle_size
        self.data["raw_bf16_bytes"] += fallback_size
        self.data["fewer_bytes"] += size < fallback_size
        self.data["more_bytes"] += size > fallback_size
        self.error.append(error)
        self.reference.append(reference)

    def result(self):
        return dict(**self.data, formats=self.formats,
                    realized_error_sq=fsum(self.error), realized_full_reference_sq=fsum(self.reference))


def controls():
    checks = Counter()
    for e in product(range(7), repeat=3):
        energy = tuple(i*i for i in e)
        for extrema in (False, True):
            low, high = rounded_sum_bounds(energy, F(1), extrema)
            assert low <= sum(e) <= high
            checks["norm_sum"] += 1
    grid = tuple(F(i, 8) for i in range(-4, 9))
    for v0, v1, w0, w1 in product(range(-2, 3), repeat=4):
        stat = gram((v0, v1), (w0, w1))
        values = [squared_error(stat, r) for r in grid]
        assert square_limit(stat, (grid[0], grid[-1]), 0) == max(values)
        for budget in (F(1), F(4), F(16)):
            if triangle_allows(stat, (grid[0], grid[-1]), 0, budget):
                assert max(values) <= budget
        assert values == [(v0 + r*w0)**2 + (v1 + r*w1)**2 for r in grid]
        checks["endpoint"] += 1
    for label, bits in (("int4", 4), ("int6", 6), ("int8", 8)):
        limit = (1 << (bits - 1)) - 1
        assert storage(label, 128) >= ceil(128*bits/8) + 2
        assert narrow_integer([limit, -limit], bits) == [limit, -limit]
        checks["packing"] += 1
    # A reference dip between two safe endpoints makes a relative
    # certificate fail even for constant absolute error.
    interval = F(0), F(1)
    ref = F(1, 100) + F(1, 4), -F(1, 2), F(1)
    comparison = (F(1, 25) - ref[0], -ref[1], -ref[2])
    assert max(squared_error(comparison, r) for r in interval) < 0
    assert quadratic_max(comparison, interval) == F(3, 100)
    checks["relative_interior"] += 1
    # Two opposed endpoint residuals fit a shared tolerance together.
    # Either one alone can pass, but treating their scalars as independent
    # makes it illegal to reduce the precision of both simultaneously.
    batch = [(F(1, 2), [(10, 0, 0), (5, 1, 0)]), (F(1, 2), [(10, 0, 0), (5, 0, 1)])]
    assert joint_capacity(batch) == (20, 15, 10)
    checks["shared_cohort"] += 1
    return checks


def audit():
    records = []
    assert len(PICKS) >= len(POSITIONS)
    for block in range(3):
        values, unit, weights, offsets, gamma, _, hashes = source_data(block)
        norms, energy = represented_norms(values, unit)
        coeffs = [units(rounded_word(gain * norm)) for gain, norm in zip(gamma, norms, strict=True)]
        for head in HEADS:
            intervals, actual = reciprocal_bounds(head, unit, norms, energy)
            assert tuple(intervals) == TIER_NAMES
            accum = {(tier, basis, divisor): RowSummary() for tier, basis, divisor in product(
                     TIER_NAMES, ("uncentered", "fixed-pivot", "adaptive-pivot"), DENOMINATORS)}
            relative = {(tier, divisor): Counter() for tier, divisor in product(TIER_NAMES, RELATIVE_DENOMINATORS)}
            cohorts = {(tier, divisor): [] for tier, divisor in product(("prefix", "extrema", "group32"),
                                                                         RELATIVE_DENOMINATORS)}
            for pick in PICKS:
                evaluate_row(pick, head, values, unit, weights, coeffs, offsets, intervals, actual, accum,
                             relative, cohorts)
            records.append(dict(block=block, head=head, hashes=hashes, rows=len(PICKS), actual=float(actual),
                                bounds={k: [float(lo), float(hi)] for k, (lo, hi) in intervals.items()},
                                policies={"/".join(map(str, key)): value.result() for key, value in accum.items()},
                                relative={"/".join(map(str, key)): value for key, value in relative.items()},
                                cohorts=summarize_cohorts(cohorts)))
            print(f"GRN block {block}, {head} complete channels, {len(PICKS)} rows.", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    checked = controls()
    result = audit()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(gzip.compress(json.dumps(dict(controls=checked, blocks=result), allow_nan=False).encode(), mtime=0))
    print(f"Verified {dict(checked)} and {len(result)} GRN retention profiles.")


if __name__ == "__main__":
    main()
