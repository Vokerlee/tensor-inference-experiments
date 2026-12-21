"""Compare complete K128 masks and native-group INT8 on frozen GRN/FC2 rows."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from archived_grn_fc2_credit import K, PROTOCOL, load, metrics, operands, signed_mass


DIVISORS = (64, 128, 256)
PACKET = 128
GROUP = 32
RANGES = ((0, 256), (256, K))
POLICIES = ("archive_precision", "tuned_precision", "implicit_zero", "mask_only", "joint")


@dataclass(frozen=True)
class Option:
    retained: int
    scale_level: int
    declared_issues: int
    physical_issues: int
    errors: tuple
    lower: tuple
    upper: tuple


@dataclass(frozen=True)
class Action:
    key: tuple
    exact: int
    upper: int
    declared_issues: int
    physical_issues: int
    contexts: int


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def rounded_values(values, step):
    result = []
    for value in values:
        quotient, remainder = divmod(value, step)
        code = quotient + (2 * remainder > step or (2 * remainder == step and quotient % 2))
        assert -127 <= code <= 127
        result.append(step * code)
    return result


def group_choices(values, weights, extrema):
    packets = len(values) // PACKET
    options = []
    for retained in range(1 << packets):
        kept = [value if retained & (1 << (i // PACKET)) else 0
                for i, value in enumerate(values)]
        maximum = max(map(abs, kept))

        def add(choice, level, declared):
            residual = [q - x for q, x in zip(choice, values, strict=True)]
            masses = [signed_mass(residual[i:i + GROUP]) for i in range(0, len(values), GROUP)]
            lower, upper = [], []
            for range_row in extrema:
                lower.append(sum(lo * pos + hi * neg for (lo, hi), (pos, neg)
                                 in zip(range_row, masses, strict=True)))
                upper.append(sum(hi * pos + lo * neg for (lo, hi), (pos, neg)
                                 in zip(range_row, masses, strict=True)))
            errors = tuple(dot(weight, residual) for weight in weights)
            assert all(lo <= error <= hi for lo, error, hi in zip(lower, errors, upper, strict=True))
            active_packets = sum(any(choice[i:i + PACKET]) for i in range(0, len(values), PACKET))
            physical = active_packets if level == -1 else int(active_packets > 0)
            options.append(Option(retained, level, declared, physical, errors, tuple(lower), tuple(upper)))

        add(kept, -1, retained.bit_count())
        if retained == 0:
            continue
        required = (maximum + 126) // 127
        step = 1 << (required - 1).bit_length() if required else 1
        level = 0
        while True:
            add(rounded_values(kept, step), level, 1)
            if step >= 2 * maximum:
                break
            step *= 2
            level += 1
    return options


def prepare_layers(weights):
    result = []
    for first, last in RANGES:
        local = [weight[first:last] for weight in weights]
        extrema = [tuple((min(weight[i:i + GROUP]), max(weight[i:i + GROUP]))
                         for i in range(0, len(weight), GROUP)) for weight in local]
        result.append((local, extrema))
    return result


def row_choices(row, weights, offset, prepared):
    reference = sum((bias + dot(weight, row)) ** 2 for weight, bias in zip(weights, offset, strict=True))
    lower_reference = 0
    source_masses = [signed_mass(row[i:i + GROUP]) for i in range(0, K, GROUP)]
    for left, right, bias in zip(prepared[0][1], prepared[1][1], offset, strict=True):
        lo = hi = bias
        for (minimum, maximum), (pos, neg) in zip((*left, *right), source_masses, strict=True):
            lo += minimum * pos + maximum * neg
            hi += maximum * pos + minimum * neg
        lower_reference += max(0, lo, -hi) ** 2
    assert 0 < reference and lower_reference <= reference

    options = [group_choices(row[first:last], *data)
               for (first, last), data in zip(RANGES, prepared, strict=True)]
    menus = {name: [] for name in POLICIES}
    for left, right in product(*options):
        whole = left.retained == 3 and right.retained == 1
        wide = left.scale_level == right.scale_level == -1
        error = sum((a + b) ** 2 for a, b in zip(left.errors, right.errors, strict=True))
        upper = sum(max(abs(a + b), abs(c + d)) ** 2
                    for a, b, c, d in zip(left.lower, right.lower, left.upper, right.upper, strict=True))
        assert error <= upper
        action = Action((left.retained, left.scale_level, right.retained, right.scale_level),
                        error, upper, left.declared_issues + right.declared_issues,
                        left.physical_issues + right.physical_issues,
                        int(left.physical_issues > 0) | (int(right.physical_issues > 0) << 1))
        menus["joint"].append(action)
        if wide:
            menus["mask_only"].append(action)
        if whole:
            menus["implicit_zero"].append(action)
            menus["tuned_precision"].append(action)
            if max(left.scale_level, right.scale_level) <= 0:
                menus["archive_precision"].append(action)
    return reference, lower_reference, menus


def issue_cost(action, policy):
    if policy in ("archive_precision", "tuned_precision"):
        return action.declared_issues
    return action.physical_issues


def count_contexts(context_choices):
    unions = {0}
    for choices in context_choices:
        unions = {old | context for old in unions for context in choices}
    return min(context.bit_count() for context in unions)


def evaluate(rows, divisor):
    policies = {}
    for name in POLICIES:
        costs = []
        contexts = []
        for reference, _, menus in rows:
            valid = [action for action in menus[name] if action.exact * divisor**2 <= reference]
            optimum = min(issue_cost(action, name) for action in valid)
            costs.append(optimum)
            contexts.append({action.contexts for action in valid if issue_cost(action, name) == optimum})
        assert len(rows) == 12
        used = sum(count_contexts(contexts[i:i + 4]) for i in range(0, len(rows), 4))
        policies[name] = dict(issues=sum(costs), rhs_groups=used, row_costs=costs)

    valid_fixed = None
    for reference, _, menus in rows:
        allowed = {action.key: action.physical_issues for action in menus["joint"]
                   if action.exact * divisor**2 <= reference}
        if valid_fixed is None:
            valid_fixed = allowed
        else:
            valid_fixed = {key: cost + allowed[key] for key, cost in valid_fixed.items() if key in allowed}
    policies["fixed_joint"] = dict(issues=min(valid_fixed.values()))
    for label, field in (("joint_bound_exact_ref", 0), ("joint_bound_causal", 1)):
        costs = []
        for row in rows:
            candidates = [action.physical_issues for action in row[2]["joint"]
                          if action.upper * divisor**2 <= row[field]]
            costs.append(min(candidates))
        policies[label] = dict(issues=sum(costs))
    baseline = policies["tuned_precision"]["row_costs"]
    joint = policies["joint"]["row_costs"]
    assert all(a <= b for a, b in zip(joint, baseline, strict=True))
    policies["rows_improved_vs_tuned_precision"] = sum(a < b for a, b in zip(joint, baseline, strict=True))
    return policies


def run():
    protocol = json.loads(PROTOCOL.read_text())
    positions = [position for cohort in protocol["spatial_cohorts"] for position in cohort]
    assert protocol["blocks"] == [0, 1, 2] and len(positions) == 12
    layers = []
    identities = {}
    minimum_mask_error = None

    for layer in protocol["blocks"]:
        source = load(layer, positions)
        weights, values, offset = operands(source)
        identities.update(source[-1])
        prepared = prepare_layers(weights)
        rows = [row_choices(row, weights, offset, prepared) for row in values]
        parent = metrics(weights, values[0], offset, {})
        assert rows[0][0] == parent["reference"]
        archived = {a.key: a.exact for a in rows[0][2]["archive_precision"]}
        assert [archived[3, a, 1, b] for a, b in ((-1, -1), (0, -1), (-1, 0), (0, 0))] == parent["exact"]
        for reference, _, menus in rows:
            masked = [a.exact for a in menus["joint"] if a.key[0] != 3 or a.key[2] != 1]
            ratio = Fraction(min(masked), reference)
            minimum_mask_error = ratio if minimum_mask_error is None else min(minimum_mask_error, ratio)
        layers.append(dict(block=layer, comparisons={str(d): evaluate(rows, d) for d in DIVISORS}))

    totals = {}
    for divisor in DIVISORS:
        cases = [layer["comparisons"][str(divisor)] for layer in layers]
        total = {name: dict(issues=sum(case[name]["issues"] for case in cases))
                 for name in (*POLICIES, "fixed_joint", "joint_bound_exact_ref", "joint_bound_causal")}
        for name in POLICIES:
            total[name]["rhs_groups"] = sum(case[name]["rhs_groups"] for case in cases)
        total["rows_improved_vs_tuned_precision"] = sum(c["rows_improved_vs_tuned_precision"] for c in cases)
        totals[str(divisor)] = total
    return dict(rows=36, layers=layers, totals=totals, input_sha256=identities,
                minimum_mask_relative_squared_error=(minimum_mask_error.numerator, minimum_mask_error.denominator),
                reference_issue_count=108, reference_prepared_rhs_groups=18)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
