"""Exact reference model for interval-certified code-space recovery.

This is rational/fixed-point research code, not a FP32 kernel or cycle model.
Only output codes escape the region; internal reference residuals are not
claimed equal to trial residuals. Preparation and coefficient delivery are paid.
"""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F


@dataclass(frozen=True)
class Prepared:
    t: tuple
    r: tuple
    columns: tuple
    beta: tuple


def prepare(rows):
    """Form R=T-T R using the existing strict triangular dependency order."""
    rows = tuple(dict(row) for row in rows)
    if not rows:
        raise ValueError("a nonempty feedback operator is required")
    result = []
    for i, original in enumerate(rows):
        if any(type(j) is not int or not 0 <= j < i or not isinstance(v, F)
               for j, v in original.items()):
            raise ValueError("exact strictly lower triangular entries are required")
        row = dict(original)
        for k, coefficient in original.items():
            for j, value in result[k].items():
                row[j] = row.get(j, F(0)) - coefficient * value
        result.append({j: v for j, v in sorted(row.items()) if v})
    rows = tuple({j: v for j, v in sorted(row.items()) if v} for row in rows)
    columns = [[] for _ in rows]
    for i, row in enumerate(result):
        for j, value in row.items():
            columns[j].append((i, value))
    return Prepared(rows, tuple(result), tuple(tuple(c) for c in columns),
                    tuple(sum(map(abs, row.values()), F(0)) for row in result))


def rounded(value, step):
    if not isinstance(step, F) or step <= 0:
        raise ValueError("a positive exact quantizer step is required")
    quotient = value / step
    floor = quotient.numerator // quotient.denominator
    remainder = quotient - floor
    return floor + (remainder > F(1, 2) or remainder == F(1, 2) and floor % 2 != 0)


def margin(value, step):
    quotient = value / step
    return abs(quotient - quotient.numerator // quotient.denominator - F(1, 2)) * step


def boundary_mask(prepared, source, step):
    return tuple(i for i, x in enumerate(source)
                 if margin(x, step) <= 3 * prepared.beta[i] * step / 2)


def cohort_filter(prepared, source, step, *, details=False):
    maximum, passed, tested, rounds, margins = F(0), True, 0, 0, 0
    for i, x in enumerate(source):
        tested += 1
        bound = prepared.beta[i] * maximum
        if bound:
            margins += 1
            if bound >= margin(x, step):
                passed = False
                break
        maximum = max(maximum, abs(rounded(x, step) * step - x))
        rounds += 1
    counts = {"bound_products": tested, "source_reads": tested, "rounds": rounds,
              "margin_tests": margins, "prefix_max_updates": rounds,
              "full_reference_calls": 0 if passed else 1}
    return (passed, counts) if details else passed


def _power_of_two(value):
    return bool(value) and (abs(value.numerator) & (abs(value.numerator) - 1) == 0
                            and value.denominator & (value.denominator - 1) == 0)


class Work:
    def __init__(self):
        self.counts = Counter()

    def product(self, coefficient, operand, kind):
        self.counts[kind + "_terms"] += 1
        self.counts["coefficient_reads"] += 1
        self.counts["operand_reads"] += 1
        if not operand:
            self.counts["zero_terms"] += 1
        elif _power_of_two(coefficient) or kind == "update" and _power_of_two(operand):
            self.counts["shift_terms"] += 1
        else:
            self.counts["multiply_terms"] += 1
        self.counts["additions"] += 1
        return coefficient * operand

    def ledger(self):
        names = ("query_terms", "update_terms", "direct_terms", "shift_terms",
                 "multiply_terms", "zero_terms", "additions", "coefficient_reads", "operand_reads")
        return {name: self.counts[name] for name in names}


def direct(prepared, source, step, *, transformed=False):
    work, codes, values, residuals = Work(), [], [], []
    rows = prepared.r if transformed else prepared.t
    for i, row in enumerate(rows):
        value = source[i]
        for j, coefficient in row.items():
            operand = codes[j] * step - source[j] if transformed else residuals[j]
            value += work.product(coefficient, operand, "direct")
        code = rounded(value, step)
        codes.append(code)
        values.append(value)
        residuals.append(code * step - value)
    return tuple(codes), tuple(values), tuple(residuals), work.ledger()


def repair(prepared, source, step, *, mode="interval", trace=False):
    """Return exact reference codes by lazy rows or the support-aware control.

    Mask mode is admitted only by the explicit norm premise. Neither mode
    assumes that code equality supplies original residual state for fallback.
    """
    source = tuple(source)
    if len(source) != len(prepared.t) or mode not in {"interval", "mask"}:
        raise ValueError("source shape or repair mode is outside the contract")
    if mode == "mask" and max(prepared.beta) >= F(1, 3):
        raise ValueError("the boundary mask premise is not established")
    trial, mask = [], []
    for i, x in enumerate(source):
        trial.append(rounded(x, step))
        if mode == "mask" and margin(x, step) <= 3 * prepared.beta[i] * step / 2:
            mask.append(i)
    trial, mask = tuple(trial), tuple(mask)
    correction = [F(0)] * len(source)
    codes, queries, query_values, changes, traces = [], [], [], [], []
    work, maximum, certified_changes = Work(), F(0), []
    mask_set = set(mask)
    for i, x in enumerate(source):
        bound = prepared.beta[i] * maximum if mode == "interval" else None
        center = x + correction[i]
        low, high = ((rounded(center - bound, step), rounded(center + bound, step))
                     if mode == "interval" else (None, None))
        queried = (low != high if mode == "interval" else i in mask_set and bool(prepared.r[i]))
        base = None
        if queried:
            base = F(0)
            for j, coefficient in prepared.r[i].items():
                base += work.product(coefficient, trial[j] * step - source[j], "query")
            code = rounded(center + base, step)
            queries.append(i)
            query_values.append(base)
        elif mode == "mask":
            code = trial[i]
        else:
            code = low
        difference = (code - trial[i]) * step
        if difference:
            changes.append(i)
            if not queried:
                certified_changes.append(i)
            for j, coefficient in prepared.columns[i]:
                correction[j] += work.product(coefficient, difference, "update")
        codes.append(code)
        if trace:
            traces.append((center, bound, low, high, base, code, difference))
        if mode == "interval":
            maximum = max(maximum, abs(trial[i] * step - x))
    return {
        "codes": tuple(codes), "trial": trial, "queries": tuple(queries),
        "query_values": tuple(query_values), "changes": tuple(changes),
        "certified_changes": tuple(certified_changes), "mask": mask,
        "work": work.ledger(), "trace": tuple(traces),
        "scalar_work": {
            "trial_rounds": len(source),
            "endpoint_rounds": 2 * len(source) if mode == "interval" else 0,
            "exact_rounds": len(queries),
            "prefix_max_updates": len(source) if mode == "interval" else 0,
            "bound_products": len(source) if mode == "interval" else 0,
            "mask_margin_tests": len(source) if mode == "mask" else 0,
            "mask_radius_products": len(source) if mode == "mask" else 0,
            "code_difference_tests": len(source),
            "source_reads_sequential": 2 * len(source),
            "query_source_and_trial_reads_each": work.counts["query_terms"],
            "correction_read_write_pairs": work.counts["update_terms"],
        },
        "state": {
            "source_bf16_bytes_if_admitted": 2 * len(source),
            "trial_codes": len(trial), "correction_int64_bytes": 8 * len(source),
            "row_bounds_int64_bytes": 8 * len(source),
            "r_coefficient_cells": sum(map(len, prepared.r)),
            "column_index_references": sum(map(len, prepared.r)),
            "trial_residuals": "reconstructible from retained source and trial codes",
            "dual_layout_cost": "coefficient transpose/indices/service separately paid",
            "native_transactions": None, "energy": None,
        },
    }
