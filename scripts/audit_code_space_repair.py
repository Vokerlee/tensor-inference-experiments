"""Independent integer audit of the frozen exact code-space repair corpus.

No candidate or producer imports. Checks source domain, reference recurrence,
inverse identity, rounding cells, repair traces, priced ledgers and signed
integer widths. This is not a native FP32 or accelerator energy experiment.
"""

import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import traceback

from audit_floating_observations import source as bf16_value
from audit_safe_retargeting import fp8


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("query_terms", "update_terms", "direct_terms", "shift_terms",
          "multiply_terms", "zero_terms", "additions", "coefficient_reads", "operand_reads")
PARAMETERS = (("1/64", "1/64", "0"), ("1/64", "-1/64", "0"),
              ("-1/64", "1/64", "0"), ("-1/64", "-1/64", "0"),
              ("0", "0", "0"), ("1/2", "1/2", "0"),
              ("-1/2", "1/2", "0"), ("1/4", "1", "0"))
FILES = {"scripts/code_space_repair.py", "scripts/probe_code_space_repair.py",
         "scripts/audit_code_space_repair.py", ".github/workflows/code-space-repair.yml",
         "scripts/safe_retargeting.py", "scripts/floating_observations.py",
         "scripts/audit_safe_retargeting.py", "scripts/audit_floating_observations.py",
         "scripts/research_log_capsule.py"}


def rational(pair):
    assert len(pair) == 2 and all(type(v) is int for v in pair) and pair[1] > 0
    return F(*pair)


def pot(integer):
    magnitude = abs(integer)
    return magnitude != 0 and magnitude & (magnitude - 1) == 0


class IntegerArithmetic:
    def __init__(self):
        self.value_bits = 1
        self.product_bits = 1

    def value(self, integer):
        assert type(integer) is int
        bits = abs(integer).bit_length() + 1
        assert bits < 64, "frozen signed-int64 guard"
        self.value_bits = max(self.value_bits, bits)
        return integer

    def multiply(self, coefficient, operand):
        product = coefficient.numerator * operand
        bits = abs(product).bit_length() + 1
        assert bits < 64, "prealignment integer product overflow"
        self.product_bits = max(self.product_bits, bits)
        value, remainder = divmod(product, coefficient.denominator)
        assert remainder == 0, "fixed-point quantum does not represent this operation"
        return self.value(value)


def q(value, step):
    assert step > 0
    floor, remainder = divmod(value, step)
    if 2 * remainder > step or 2 * remainder == step and floor & 1:
        floor += 1
    return floor


def distance(value, step):
    assert step % 2 == 0
    return abs(value % step - step // 2)


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def beta(matrix):
    return [sum(map(abs, row.values()), F(0)) for row in matrix]


def r_hash(matrix):
    data = [[i, j, c.numerator, c.denominator]
            for i, row in enumerate(matrix) for j, c in sorted(row.items())]
    return sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def term(coefficient, operand, kind, arithmetic, ledger):
    ledger[kind + "_terms"] += 1
    ledger["coefficient_reads"] += 1
    ledger["operand_reads"] += 1
    ledger["additions"] += 1
    if operand == 0:
        ledger["zero_terms"] += 1
    elif pot(coefficient.numerator) and pot(coefficient.denominator) or kind == "update" and pot(operand):
        ledger["shift_terms"] += 1
    else:
        ledger["multiply_terms"] += 1
    return arithmetic.multiply(coefficient, operand)


def vector_ledger(counts):
    return [counts[k] for k in FIELDS]


def reference(matrix, source, step, arithmetic, *, inverse=False):
    values, residuals, codes, counts = [], [], [], Counter()
    for i, row in enumerate(matrix):
        value = source[i]
        for j, coefficient in sorted(row.items()):
            operand = codes[j] * step - source[j] if inverse else residuals[j]
            value = arithmetic.value(value + term(coefficient, operand, "direct", arithmetic, counts))
        code = q(value, step)
        values.append(value)
        residuals.append(arithmetic.value(code * step - value))
        codes.append(code)
    return codes, values, residuals, vector_ledger(counts)


def simulate(matrix, source, step, arithmetic, *, mask_mode=False):
    row_beta = beta(matrix)
    if mask_mode:
        assert max(row_beta) < F(1, 3)
    trial = [q(x, step) for x in source]
    error = [arithmetic.value(c * step - x) for c, x in zip(trial, source, strict=True)]
    support = [i for i, x in enumerate(source)
               if 2 * distance(x, step) <= 3 * row_beta[i] * step]
    support_set = set(support)
    correction = [0] * len(source)
    codes, queries, query_values, changes, certified, traces = [], [], [], [], [], []
    counts, maximum = Counter(), 0
    for i, row in enumerate(matrix):
        center = arithmetic.value(source[i] + correction[i])
        if mask_mode:
            bound, low, high = None, None, None
            needed = i in support_set and bool(row)
        else:
            bound = arithmetic.multiply(row_beta[i], maximum)
            low, high = q(arithmetic.value(center - bound), step), q(arithmetic.value(center + bound), step)
            needed = low != high
        base = None
        if needed:
            base = 0
            for j, coefficient in sorted(row.items()):
                base = arithmetic.value(base + term(coefficient, error[j], "query", arithmetic, counts))
            code = q(arithmetic.value(center + base), step)
            queries.append(i)
            query_values.append(base)
        else:
            code = trial[i] if mask_mode else low
        difference = arithmetic.value((code - trial[i]) * step)
        if difference:
            changes.append(i)
            if not needed:
                certified.append(i)
            for future in range(i + 1, len(source)):
                if i in matrix[future]:
                    correction[future] = arithmetic.value(correction[future] +
                        term(matrix[future][i], difference, "update", arithmetic, counts))
        codes.append(code)
        traces.append([center, bound, low, high, base, code, difference])
        maximum = max(maximum, abs(error[i]))
    return {"codes": codes, "queries": queries, "query_values": query_values,
            "changes": changes, "certified_changes": certified, "trace": traces,
            "trial": trial, "support": support, "work": counts}


def compact(result):
    return [result["codes"], result["queries"], result["query_values"],
            result["changes"], vector_ledger(result["work"])]


def cohort(matrix, source, step, arithmetic, *, details=False):
    maximum, tested, rounds, margins, passed = 0, 0, 0, 0, True
    for row, x in zip(beta(matrix), source, strict=True):
        tested += 1
        bound = arithmetic.multiply(row, maximum)
        if bound:
            margins += 1
            if bound >= distance(x, step):
                passed = False
                break
        maximum = max(maximum, abs(q(x, step) * step - x))
        rounds += 1
    counts = {"bound_products": tested, "source_reads": tested, "rounds": rounds,
              "margin_tests": margins, "prefix_max_updates": rounds,
              "full_reference_calls": 0 if passed else 1}
    return (passed, counts) if details else passed


def check_small_operator(meta, index):
    assert meta["id"] == index and meta["parameters"] == list(PARAMETERS[index])
    a, b, c = map(F, PARAMETERS[index])
    t = [{}, {0: a}, {0: c, 1: b}]
    r = [{}, {0: a}, {0: c - a * b, 1: b}]
    t = [{j: x for j, x in row.items() if x} for row in t]
    r = [{j: x for j, x in row.items() if x} for row in r]
    assert meta["r_sha256"] == r_hash(r)
    assert meta["unit"] == [1, 65536] and meta["step"] == [1, 4]
    assert meta["mask_refused"] == (max(beta(r)) >= F(1, 3))
    return t, r


def check_large_operator(meta, length, seed):
    assert meta["id"] == f"{length}:{seed}" and meta["K"] == length and meta["seed"] == seed
    n1, n2, n3 = ((length + i) // 3 for i in range(3))
    assert meta["sizes"] == [n1, n2, n3] and meta["unit"] == [1, 2**31] and meta["step"] == [1, 8]
    rng = Random(seed)
    expected = []
    for a, b in ((n2, n1), (n3, n2)):
        expected.append([[0 if j > i else 1 if j == i else rng.choice((-1, 1))
                          for j in range(b)] for i in range(a)])
    assert [meta["P"], meta["S"]] == expected
    p, s = expected
    t = [{} for _ in range(length)]
    r = [{} for _ in range(length)]
    for i in range(n2):
        for j in range(n1):
            if p[i][j]:
                t[n1 + i][j] = r[n1 + i][j] = F(p[i][j], 4096)
    preparation_maximum = 0
    for i in range(n3):
        for j in range(n2):
            if s[i][j]:
                t[n1 + n2 + i][n1 + j] = r[n1 + n2 + i][n1 + j] = F(s[i][j], 4096)
        for j in range(n1):
            coefficient = sum(s[i][k] * p[k][j] for k in range(n2))
            preparation_maximum = max(preparation_maximum, abs(coefficient))
            if coefficient:
                r[n1 + n2 + i][j] = F(-coefficient, 2**24)
    r = [dict(sorted(row.items())) for row in r]
    assert r_hash(r) == meta["r_sha256"]
    assert list(map(rational, meta["beta"])) == beta(r) and max(beta(r)) < F(1, 24)
    assert [bf16_value(w) for w in meta["W_bf16"]] == [F(1)] * length + [-v for row in r for v in row.values()]
    assert meta["preparation"]["T_cells"] == sum(map(len, t))
    assert meta["preparation"]["R_cells"] == sum(map(len, r))
    assert meta["preparation"]["exact_inverse_products"] == sum(len(r[k]) for row in t for k in row)
    assert meta["preparation"]["beta_and_column_visits_each"] == sum(map(len, r))
    assert meta["preparation"]["SP_dense_upper_terms"] == n1 * n2 * n3
    assert preparation_maximum <= n2
    return t, r


def expected_indices(length, name):
    formulas = {
        "grid": lambda i: 16 * (i % 8), "midpoints": lambda i: 8 + 16 * (i % 8),
        "balanced": lambda i: (37 * i + 11) % 128,
        "near_boundaries": lambda i: 16 * (i % 8) + (7 if i % 2 == 0 else 9),
        "few_midpoints": lambda i: 16 * (i % 8) + (8 if i % 31 == 0 else 0),
        "same_midpoint": lambda i: 24,
    }
    assert name in formulas
    return [formulas[name](i) for i in range(length)]


def check_detail(observed, expected, length, r, mask_mode):
    for key in ("codes", "queries", "query_values", "changes", "certified_changes", "trial", "trace"):
        assert observed[key] == expected[key], key
    assert observed["mask"] == (expected["support"] if mask_mode else [])
    assert observed["work"] == dict(zip(FIELDS, vector_ledger(expected["work"]), strict=True))
    query_count = len(expected["queries"])
    update_terms = expected["work"]["update_terms"]
    scalar = observed["scalar_work"]
    assert scalar == {
        "trial_rounds": length, "endpoint_rounds": 0 if mask_mode else 2 * length,
        "exact_rounds": query_count, "prefix_max_updates": 0 if mask_mode else length,
        "bound_products": 0 if mask_mode else length, "mask_margin_tests": length if mask_mode else 0,
        "mask_radius_products": length if mask_mode else 0, "code_difference_tests": length,
        "source_reads_sequential": 2 * length,
        "query_source_and_trial_reads_each": expected["work"]["query_terms"],
        "correction_read_write_pairs": update_terms,
    }
    state = observed["state"]
    assert state["source_bf16_bytes_if_admitted"] == 2 * length and state["trial_codes"] == length
    assert state["correction_int64_bytes"] == state["row_bounds_int64_bytes"] == 8 * length
    assert state["r_coefficient_cells"] == state["column_index_references"] == sum(map(len, r))
    assert state["native_transactions"] is None and state["energy"] is None
    assert state["trial_residuals"] and state["dual_layout_cost"]


def check_large(row, operators, arithmetic):
    assert row["operator"] in operators
    t, r, length = operators[row["operator"]]
    indices = expected_indices(length, row["pattern"])
    assert row["indices"] == indices
    unit, step = F(1, 2**31), 2**28
    source = [(128 + v) * 2**24 for v in indices]
    assert [bf16_value(w) for w in row["source_bf16"]] == [v * unit for v in source]
    exact = reference(t, source, step, arithmetic)
    transformed = reference(r, source, step, arithmetic, inverse=True)
    assert exact[0] == transformed[0]
    assert row["reference"] == {"codes": exact[0], "values": exact[1], "residuals": exact[2],
                                "work": dict(zip(FIELDS, exact[3], strict=True))}
    assert row["transformed"] == {"codes": transformed[0], "work": dict(zip(FIELDS, transformed[3], strict=True))}
    interval = simulate(r, source, step, arithmetic)
    masked = simulate(r, source, step, arithmetic, mask_mode=True)
    assert interval["codes"] == masked["codes"] == exact[0]
    check_detail(row["interval"], interval, length, r, False)
    check_detail(row["mask"], masked, length, r, True)
    midpoint_set = {i for i, v in enumerate(indices) if v % 16 == 8}
    assert row["raw_midpoints"] == sorted(midpoint_set)
    assert row["boundary_mask"] == interval["support"]
    # Zero-radius rows may include their midpoints too; every other boundary
    # mask element must still be a true raw midpoint on this declared grid.
    assert set(interval["support"]) <= midpoint_set
    bound = sum(len(r[i]) + sum(i in future for future in r) for i in midpoint_set)
    for result in (interval, masked):
        assert set(result["queries"]) <= midpoint_set and set(result["changes"]) <= midpoint_set
        assert result["work"]["query_terms"] + result["work"]["update_terms"] <= bound
    assert [fp8(w, "e4m3fn") for w in row["fp8"]] == [F(c, 8) for c in exact[0]]
    assert (row["cohort_passed"], row["cohort_scalar_work"]) == cohort(r, source, step, arithmetic, details=True)
    if row["cohort_passed"]:
        assert interval["trial"] == exact[0]
    return {"operator": row["operator"], "pattern": row["pattern"],
            "midpoints": len(midpoint_set), "queries": len(interval["queries"]),
            "changes": len(interval["changes"]), "reference_terms": exact[3][2],
            "inverse_terms": transformed[3][2],
            "interval": dict(row["interval"]["work"]), "mask": dict(row["mask"]["work"]),
            "cohort_passed": row["cohort_passed"], "boundary_term_bound": bound}


def check_controls(path, arithmetic):
    records = list(rows(path))
    assert [r["id"] for r in records] == ["invalid_local_repair", "certified_change"]
    t = [{}, {0: F(1, 4)}, {1: F(1)}]
    r = [{}, {0: F(1, 4)}, {0: F(-1, 4), 1: F(1)}]
    source, unit = [16, 12, 44], F(1, 64)
    exact = reference(t, source, 64, arithmetic)
    result = simulate(r, source, 64, arithmetic)
    first = records[0]
    assert list(map(rational, first["source"])) == [v * unit for v in source]
    assert first["reference_codes"] == result["codes"] == exact[0] == [0, 0, 1]
    assert list(map(rational, first["reference_residuals"])) == [v * unit for v in exact[2]]
    check_detail(first["candidate"], result, 3, r, False)
    assert first["naive_last"] == q(source[2] - source[1], 64) == 0
    r = [{}, {0: F(-1)}, {1: F(1)}, {2: F(1)}]
    t = [{}, {0: F(-1)}, {0: F(-1), 1: F(1)}, {0: F(-1), 1: F(1), 2: F(1)}]
    second = records[1]
    assert list(map(rational, second["source"])) == [F(3, 8), F(3, 8), F(0), F(0)]
    result = simulate(r, [3, 3, 0, 0], 8, arithmetic)
    assert second["reference_codes"] == reference(t, [3, 3, 0, 0], 8, arithmetic)[0] == [0, 1, 1, 1]
    check_detail(second["candidate"], result, 4, r, False)
    assert result["certified_changes"] == [2, 3] and second["faulty_codes"] == [0, 1, 1, 0]
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    destination = parser.parse_args().directory
    try:
        manifest = json.loads((destination / "manifest.json").read_text())
        assert set(manifest["sources"]) == FILES
        for name, digest in manifest["sources"].items():
            assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
        assert set(manifest["files"]) == {"operators.json", "small.jsonl", "large.jsonl", "controls.jsonl"}
        for name, item in manifest["files"].items():
            content = (destination / name).read_bytes()
            assert len(content) == item["bytes"] and sha256(content).hexdigest() == item["sha256"]
        operators = json.loads((destination / "operators.json").read_text())
        assert operators["work_fields"] == list(FIELDS)
        small = [check_small_operator(meta, i) for i, meta in enumerate(operators["small"])]
        assert len(small) == 8
        arithmetic, totals = IntegerArithmetic(), [Counter() for _ in range(8)]
        expected = ((case, indices) for case in range(8) for indices in product(range(16), repeat=3))
        count = 0
        for row, (case, indices) in zip(rows(destination / "small.jsonl"), expected, strict=True):
            assert row[0] == case and row[1] == list(indices)
            t, r = small[case]
            source, step = [(16 + i) * 4096 for i in indices], 16384
            direct_result = reference(t, source, step, arithmetic)
            inverse_result = reference(r, source, step, arithmetic, inverse=True)
            result = simulate(r, source, step, arithmetic)
            assert result["codes"] == direct_result[0] == inverse_result[0]
            assert row[2] == compact(result) and row[4:8] == [direct_result[0], direct_result[3], inverse_result[0], inverse_result[3]]
            if max(beta(r)) < F(1, 3):
                masked = simulate(r, source, step, arithmetic, mask_mode=True)
                assert masked["codes"] == direct_result[0] and row[3] == compact(masked)
            else:
                assert row[3] is None
            assert row[8] == result["trial"] and row[9] == cohort(r, source, step, arithmetic)
            if row[9]:
                assert row[8] == direct_result[0]
            for key, value in (("rows", 1), ("queries", len(result["queries"])),
                               ("changes", len(result["changes"])), ("cohort_passes", row[9]),
                               ("trial_differs", row[8] != direct_result[0])):
                totals[case][key] += value
            count += 1
        assert count == 32768
        large = {}
        for meta, (length, seed) in zip(operators["large"], product((128, 256), (17, 29, 43)), strict=True):
            t, r = check_large_operator(meta, length, seed)
            large[meta["id"]] = (t, r, length)
        expected_large = [(f"{k}:{s}", p) for k in (128, 256) for s in (17, 29, 43)
                          for p in ("grid", "midpoints", "balanced", "near_boundaries", "few_midpoints", "same_midpoint")]
        large_rows = list(rows(destination / "large.jsonl"))
        assert [(r["operator"], r["pattern"]) for r in large_rows] == expected_large
        summary = [check_large(row, large, arithmetic) for row in large_rows]
        controls = check_controls(destination / "controls.jsonl", arithmetic)
        damages = []
        original = large_rows[0]
        for label in ("output", "binding", "ledger", "coefficient", "certified_update"):
            try:
                if label == "coefficient":
                    damaged = deepcopy(operators["small"][0]); damaged["r_sha256"] = "0" * 64
                    check_small_operator(damaged, 0)
                elif label == "certified_update":
                    assert controls[1]["faulty_codes"] == controls[1]["candidate"]["codes"]
                else:
                    damaged = deepcopy(original)
                    if label == "output":
                        damaged["interval"]["codes"][0] += 1
                    elif label == "binding":
                        damaged["operator"] = "stale:epoch"
                    else:
                        damaged["interval"]["work"]["query_terms"] += 1
                    check_large(damaged, large, arithmetic)
            except AssertionError:
                damages.append(label)
            else:
                raise AssertionError("independently damaged evidence was accepted")
        assert manifest["counts"] == {"small": 32768, "large": 36, "controls": 2}
        result = {"status": "PASSED", "scope": "Declared finite fixed-point domains, not FP32 conformance or energy",
                  "small": [dict(v) for v in totals], "large": summary,
                  "signed_value_bits_max": arithmetic.value_bits,
                  "prealignment_product_bits_max": arithmetic.product_bits,
                  "damages_rejected": damages, "controls": len(controls)}
        (destination / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "large"}))
    except BaseException:
        (destination / "first-audit-failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
