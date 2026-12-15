"""Complete bounded Fraction records for exact code-space repair.

Run only in the dedicated hosted CPU workflow. Fixed-point/native-value checks
are independently audited; this producer does not measure target energy.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import struct
import traceback

from code_space_repair import boundary_mask, cohort_filter, direct, prepare, repair, rounded
from safe_retargeting import _exact_words


ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = (("1/64", "1/64", "0"), ("1/64", "-1/64", "0"),
              ("-1/64", "1/64", "0"), ("-1/64", "-1/64", "0"),
              ("0", "0", "0"), ("1/2", "1/2", "0"),
              ("-1/2", "1/2", "0"), ("1/4", "1", "0"))
SOURCE_FILES = (
    "scripts/code_space_repair.py", "scripts/probe_code_space_repair.py",
    "scripts/audit_code_space_repair.py", ".github/workflows/code-space-repair.yml",
    "scripts/safe_retargeting.py", "scripts/floating_observations.py",
    "scripts/audit_safe_retargeting.py", "scripts/audit_floating_observations.py",
    "scripts/research_log_capsule.py",
)
WORK_FIELDS = ("query_terms", "update_terms", "direct_terms", "shift_terms",
               "multiply_terms", "zero_terms", "additions", "coefficient_reads", "operand_reads")


def binary(exponent):
    return F(2**exponent) if exponent >= 0 else F(1, 2**-exponent)


def integer(value, unit):
    result = value / unit
    assert result.denominator == 1
    return result.numerator


def fractions(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: fractions(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [fractions(v) for v in value]
    return value


def matrix_rows(prepared):
    return [[i, j, v.numerator, v.denominator]
            for i, row in enumerate(prepared.r) for j, v in row.items()]


def digest(prepared):
    return sha256(json.dumps(matrix_rows(prepared), separators=(",", ":")).encode()).hexdigest()


def bf16(value):
    return struct.unpack(">I", struct.pack(">f", float(value)))[0] >> 16


def compact(result, unit):
    return [list(result["codes"]), list(result["queries"]),
            [integer(v, unit) for v in result["query_values"]], list(result["changes"]),
            [result["work"][key] for key in WORK_FIELDS]]


def small_operators():
    rows = []
    for index, parameters in enumerate(PARAMETERS):
        a, b, c = map(F, parameters)
        prepared = prepare(({}, {0: a}, {0: c, 1: b}))
        try:
            repair(prepared, (F(1),) * 3, F(1, 4), mode="mask")
            mask_refused = False
        except ValueError:
            mask_refused = True
        rows.append((prepared, {"id": index, "parameters": list(parameters),
                                "unit": [1, 65536], "step": [1, 4],
                                "mask_refused": mask_refused,
                                "r_sha256": digest(prepared)}))
    return rows


def write_rows(path, rows):
    count = 0
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            count += 1
    return count


def small_rows(operators):
    for index, (prepared, _) in enumerate(operators):
        for indices in product(range(16), repeat=3):
            source = tuple(1 + F(i, 16) for i in indices)
            result = repair(prepared, source, F(1, 4))
            reference = direct(prepared, source, F(1, 4))
            transformed = direct(prepared, source, F(1, 4), transformed=True)
            masked = (repair(prepared, source, F(1, 4), mode="mask")
                      if max(prepared.beta) < F(1, 3) else None)
            yield [index, list(indices), compact(result, F(1, 65536)),
                   compact(masked, F(1, 65536)) if masked else None,
                   list(reference[0]), [reference[3][k] for k in WORK_FIELDS],
                   list(transformed[0]), [transformed[3][k] for k in WORK_FIELDS],
                   list(result["trial"]), cohort_filter(prepared, source, F(1, 4))]


def large_operator(length, seed):
    sizes = tuple((length + i) // 3 for i in range(3))
    n1, n2, n3 = sizes
    rng = Random(seed)
    def signs(rows, columns):
        return [[0 if j > i else 1 if j == i else rng.choice((-1, 1))
                 for j in range(columns)] for i in range(rows)]
    p, s = signs(n2, n1), signs(n3, n2)
    t = [{} for _ in range(length)]
    for i, row in enumerate(p):
        t[n1 + i] = {j: F(v, 4096) for j, v in enumerate(row) if v}
    for i, row in enumerate(s):
        t[n1 + n2 + i] = {n1 + j: F(v, 4096) for j, v in enumerate(row) if v}
    prepared = prepare(t)
    metadata = {"id": f"{length}:{seed}", "K": length, "seed": seed, "sizes": sizes,
                "P": p, "S": s, "r_sha256": digest(prepared), "unit": [1, 2**31],
                "step": [1, 8], "beta": fractions(prepared.beta),
                "W_bf16": [bf16(F(1)) for _ in range(length)] +
                          [bf16(-v) for row in prepared.r for v in row.values()],
                "preparation": {"T_cells": sum(map(len, prepared.t)),
                                "R_cells": sum(map(len, prepared.r)),
                                "exact_inverse_products": sum(len(prepared.r[k]) for row in prepared.t for k in row),
                                "beta_and_column_visits_each": sum(map(len, prepared.r)),
                                "SP_dense_upper_terms": n1 * n2 * n3,
                                "matrix_inverse": "finite T-TR recurrence; T^3=0"}}
    return prepared, metadata


def patterns(length):
    return {
        "grid": [16 * (i % 8) for i in range(length)],
        "midpoints": [8 + 16 * (i % 8) for i in range(length)],
        "balanced": [(37 * i + 11) % 128 for i in range(length)],
        "near_boundaries": [16 * (i % 8) + (7 if i % 2 == 0 else 9) for i in range(length)],
        "few_midpoints": [16 * (i % 8) + (8 if i % 31 == 0 else 0) for i in range(length)],
        "same_midpoint": [24] * length,
    }


def detailed(result, unit):
    return {
        **{k: fractions(v) for k, v in result.items() if k not in {"trace", "query_values"}},
        "query_values": [integer(v, unit) for v in result["query_values"]],
        "trace": [[integer(v, unit) if isinstance(v, F) else v for v in node]
                  for node in result["trace"]],
    }


def large_rows(operators):
    unit, step = binary(-31), F(1, 8)
    for prepared, metadata in operators:
        for name, indices in patterns(metadata["K"]).items():
            source = tuple(1 + F(v, 128) for v in indices)
            result = repair(prepared, source, step, trace=True)
            masked = repair(prepared, source, step, mode="mask", trace=True)
            reference = direct(prepared, source, step)
            transformed = direct(prepared, source, step, transformed=True)
            cohort_passed, cohort_work = cohort_filter(prepared, source, step, details=True)
            yield {
                "operator": metadata["id"], "pattern": name, "indices": indices,
                "source_bf16": [bf16(v) for v in source],
                "interval": detailed(result, unit), "mask": detailed(masked, unit),
                "reference": {"codes": reference[0], "values": [integer(v, unit) for v in reference[1]],
                              "residuals": [integer(v, unit) for v in reference[2]], "work": reference[3]},
                "transformed": {"codes": transformed[0], "work": transformed[3]},
                "cohort_passed": cohort_passed, "cohort_scalar_work": cohort_work,
                "raw_midpoints": [i for i, v in enumerate(indices) if v % 16 == 8],
                "boundary_mask": list(boundary_mask(prepared, source, step)),
                "fp8": [_exact_words("e4m3fn")[code * step] for code in result["codes"]],
            }


def faulty_certified_updates(prepared, source, step):
    trial = tuple(rounded(x, step) for x in source)
    errors = tuple(code * step - x for code, x in zip(trial, source, strict=True))
    correction, codes, maximum = [F(0)] * len(source), [], F(0)
    for i, x in enumerate(source):
        center, bound = x + correction[i], prepared.beta[i] * maximum
        low, high = rounded(center - bound, step), rounded(center + bound, step)
        if low == high:
            code = low
        else:
            code = rounded(center + sum((a * errors[j] for j, a in prepared.r[i].items()), F(0)), step)
            difference = (code - trial[i]) * step
            for j, a in prepared.columns[i]:
                correction[j] += a * difference
        codes.append(code)
        maximum = max(maximum, abs(errors[i]))
    return codes


def controls():
    first = prepare(({}, {0: F(1, 4)}, {1: F(1)}))
    source = (F(1, 4), F(3, 16), F(11, 16))
    reference = direct(first, source, F(1))
    result = repair(first, source, F(1), trace=True)
    trial_error2 = rounded(source[1], F(1)) - source[1]
    yield {"id": "invalid_local_repair", "source": fractions(source),
           "reference_codes": reference[0], "reference_residuals": fractions(reference[2]),
           "candidate": detailed(result, F(1, 64)),
           "naive_last": rounded(source[2] + trial_error2, F(1))}
    second = prepare(({}, {0: F(-1)}, {0: F(-1), 1: F(1)},
                      {0: F(-1), 1: F(1), 2: F(1)}))
    source = (F(3, 8), F(3, 8), F(0), F(0))
    yield {"id": "certified_change", "source": fractions(source),
           "candidate": detailed(repair(second, source, F(1), trace=True), F(1, 8)),
           "reference_codes": direct(second, source, F(1))[0],
           "faulty_codes": faulty_certified_updates(second, source, F(1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    destination = parser.parse_args().output
    destination.mkdir(parents=True, exist_ok=False)
    try:
        small = small_operators()
        large = [large_operator(k, seed) for k in (128, 256) for seed in (17, 29, 43)]
        (destination / "operators.json").write_text(json.dumps({
            "small": [m for _, m in small], "large": [m for _, m in large],
            "work_fields": WORK_FIELDS,
            "small_schema": ["operator", "source_indices", "interval", "mask_or_null", "reference_codes",
                             "reference_work", "transformed_codes", "transformed_work", "trial_codes", "cohort_passed"],
            "compact_schema": ["codes", "query_indices", "query_values_in_unit", "changed_indices", "work"],
        }, separators=(",", ":")) + "\n")
        counts = {"small": write_rows(destination / "small.jsonl", small_rows(small)),
                  "large": write_rows(destination / "large.jsonl", large_rows(large)),
                  "controls": write_rows(destination / "controls.jsonl", controls())}
        manifest = {"scope": "Fixed-point trajectory correctness and priced symbolic ledgers, not native FP32 or energy",
                    "counts": counts, "sources": {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCE_FILES},
                    "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p.read_bytes()).hexdigest()}
                              for p in sorted(destination.iterdir())}}
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        assert sum(p.stat().st_size for p in destination.iterdir()) <= 8 * 1024**2
        print(json.dumps({"producer": "COMPLETE", "counts": counts}))
    except BaseException:
        (destination / "first-producer-failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
