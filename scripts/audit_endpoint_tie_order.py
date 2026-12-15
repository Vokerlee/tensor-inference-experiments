"""Independently verify every finite cell and universal receiver-order case.

No candidate numerical module is imported. Nearest codebook search replaces
the producer's quotient codec; receiving-vector slopes replace its Gram
oracle. All arithmetic is exact integer arithmetic, with explicit scales.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
LIMIT = 0x3FC0
A = 3 * 2**132
FILES = (
    "scripts/endpoint_tie_order.py", "scripts/endpoint_tie_cells.py",
    "scripts/probe_endpoint_tie_order.py", "scripts/audit_endpoint_tie_order.py",
    "scripts/check_endpoint_tie_order.py", "scripts/research_log_capsule.py",
    ".github/workflows/endpoint-tie-order.yml",
)


class AuditError(ValueError):
    """Evidence disagrees with the frozen finite source contract."""


def equal(actual, expected, label: str) -> None:
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise AuditError(label)


def value(word: int) -> int:
    exponent = (word & 0x7F80) // 128
    mantissa = word % 128
    if exponent == 0:
        return mantissa
    return (mantissa + 128) * 2 ** (exponent - 1)


def closest(source: int, codebook: tuple[int, ...], coherent: bool) -> int:
    distances = [abs(source - point) for point in codebook]
    best = min(distances)
    choices = [i for i, distance in enumerate(distances) if distance == best]
    if len(choices) == 1:
        return choices[0]
    if coherent:
        endpoints = [i for i in choices if i in (0, len(codebook) - 1)]
        if endpoints:
            return endpoints[0]
    even = [i for i in choices if i % 2 == 0]
    if len(even) != 1:
        raise AuditError("nearest-even tie is not uniquely defined")
    return even[0]


def scalar_reference(precision: int, policy: str) -> tuple[list, list]:
    records, cells = [], []
    for word in range(LIMIT + 1):
        if word % (2 ** (8 - precision)):
            continue
        source = value(word)
        coarse = closest(source, (0, A), False)
        fine = closest(source, (0, A // 3, 2 * A // 3, A), policy == "COHERENT")
        records.append([word, coarse, fine])
        if cells and (cells[-1]["coarse"], cells[-1]["fine"]) == (coarse, fine):
            cells[-1]["upper"] = word
            cells[-1]["count"] += 1
        else:
            cells.append({"lower": word, "upper": word, "count": 1,
                          "coarse": coarse, "fine": fine})
    return records, cells


def receiver_reference(precision: int) -> list[tuple]:
    alpha = 2 ** (precision - 1)
    matrices = [
        ("identity3", [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 1),
        ("zero3", [[0, 0, 0]], 1),
        ("one_zero3", [[1, 0, 1], [0, 0, 1]], 1),
        ("epsilon3", [[1024, 1, 0], [0, 1024, 0], [0, 0, 1024]], 1024),
        ("ones3", [[1, 1, 1]], 1),
        ("sign3", [[1, 1, 1], [1, -1, 1]], 1),
    ]
    for name, shift in (("threshold_minus3", -1), ("threshold_equal3", 0),
                        ("threshold_plus3", 1)):
        t = alpha + shift
        matrices.append((name, [[t, 1, 0], [0, t, 0], [0, 0, 1]], 1))
    return matrices + [("ones2", [[1, 1]], 1),
                       ("identity2", [[1, 0], [0, 1]], 1),
                       ("identity1", [[1]], 1)]


def class_rows(matrix: list, precision: int, policy: str,
               context: str) -> tuple[list, list]:
    columns = list(zip(*matrix, strict=True))
    gram = [[sum(a * b for a, b in zip(left, right, strict=True))
             for right in columns] for left in columns]
    width = len(columns)
    if context == "ACTUAL" and (width == 1 or (policy == "RNE" and width == 2)):
        return gram, []
    rows = []
    anchors = range(width) if context == "ACTUAL" and policy == "COHERENT" else (None,)
    for anchor in anchors:
        for i in range(width):
            if i == anchor:
                continue
            total = sum(abs(entry) for j, entry in enumerate(gram[i])
                        if j not in (i, anchor))
            margin = -total if policy == "RNE" else gram[i][i] - 2**(precision - 1) * total
            rows.append({"anchor": anchor, "row": i, "diagonal": gram[i][i],
                         "off_diagonal": total, "margin": margin})
    return gram, rows


def minimum_reference(matrix: list, cells: list, indices: list,
                      anchor: int | None) -> tuple[list, int]:
    coarse = [cells[i]["coarse"] * A for i in indices]
    fine = [cells[i]["fine"] * (A // 3) for i in indices]
    vc = [sum(a * b for a, b in zip(row, coarse, strict=True)) for row in matrix]
    vf = [sum(a * b for a, b in zip(row, fine, strict=True)) for row in matrix]
    slopes = [sum(row[i] * (c - f) for row, c, f in zip(matrix, vc, vf, strict=True))
              for i in range(len(indices))]
    words = []
    for coordinate, index in enumerate(indices):
        if coordinate == anchor:
            words.append(LIMIT)
        else:
            words.append(cells[index]["upper" if slopes[coordinate] > 0 else "lower"])
    source = [value(word) for word in words]
    vx = [sum(a * b for a, b in zip(row, source, strict=True)) for row in matrix]
    direct = sum((c - x) ** 2 - (f - x) ** 2
                 for c, f, x in zip(vc, vf, vx, strict=True))
    affine = sum(c * c - f * f for c, f in zip(vc, vf, strict=True))
    affine -= 2 * sum(x * slope for x, slope in zip(source, slopes, strict=True))
    equal(direct, affine, "direct receiving loss differs from affine minimum")
    return words, direct


def load_payload(directory: Path) -> dict:
    payload = {name: json.loads((directory / (name + ".json")).read_text())
               for name in ("metadata", "scalars", "cases", "report")}
    payload["minima"] = [json.loads(line) for line in
                          (directory / "minima.jsonl").read_text().splitlines()]
    return payload


def audit_payload(payload: dict, protocol_sha256: str) -> dict:
    metadata = payload["metadata"]
    equal(metadata["format"], "endpoint-tie-order-v1", "format")
    equal(metadata["protocol_sha256"], protocol_sha256, "protocol binding")
    equal(metadata["unit_exponent"], -133, "source unit")
    equal(metadata["maximum_word"], LIMIT, "source maximum")
    equal(metadata["source_sha256"],
          {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
          "executed source hashes")
    equal(metadata["source_commit"], subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "executed revision")
    equal(len(payload["scalars"]), 11, "scalar group coverage")
    equal(len(payload["cases"]), 264, "case coverage")
    counts = Counter()
    group_index = case_index = line_index = 0
    for precision in range(3, 9):
        policies = ("COHERENT",) if precision == 3 else ("RNE", "COHERENT")
        for policy in policies:
            records, cells = scalar_reference(precision, policy)
            equal(payload["scalars"][group_index],
                  {"precision": precision, "policy": policy,
                   "records": records, "cells": cells}, "scalar words/cells/ties")
            group_index += 1
            counts["scalar_words"] += len(records)
            counts["scalar_cells"] += len(cells)
            maximum_cell = next(i for i, cell in enumerate(cells) if cell["upper"] == LIMIT)
            for name, matrix, denominator in receiver_reference(precision):
                width = len(matrix[0])
                for context in ("ACTUAL", "BOUND"):
                    case = payload["cases"][case_index]
                    gram, rows = class_rows(matrix, precision, policy, context)
                    predicted = all(row["margin"] >= 0 for row in rows)
                    start = line_index
                    best = best_index = None
                    anchors = range(width) if context == "ACTUAL" else (None,)
                    for anchor in anchors:
                        varying = [i for i in range(width) if i != anchor]
                        for combination in product(range(len(cells)), repeat=len(varying)):
                            indices = [maximum_cell] * width
                            for i, index in zip(varying, combination, strict=True):
                                indices[i] = index
                            words, contrast = minimum_reference(matrix, cells, indices, anchor)
                            if line_index >= len(payload["minima"]):
                                raise AuditError("missing cell minimum")
                            equal(payload["minima"][line_index],
                                  [case_index, anchor, indices, words, str(contrast)],
                                  "cell coverage, witness or minimum")
                            if best is None or contrast < best:
                                best, best_index = contrast, line_index
                            line_index += 1
                    safe = best >= 0
                    expected = {
                        "index": case_index, "precision": precision, "policy": policy,
                        "context": context, "receiver": name, "numerator": matrix,
                        "denominator": denominator, "gram_numerator": gram,
                        "class_rows": rows, "predicted_safe": predicted,
                        "universal_safe": safe, "minimum_contrast": str(best),
                        "minimum_record": best_index, "records_begin": start,
                        "records_end": line_index,
                    }
                    equal(case, expected, "receiver/class/universal case")
                    equal(predicted, safe, "proposed class versus independent universal oracle")
                    counts["cases"] += 1
                    counts["safe" if safe else "unsafe"] += 1
                    counts["class_mismatches"] += int(predicted != safe)
                    case_index += 1
    equal(line_index, len(payload["minima"]), "extra cell minima")
    counts["cell_minima"] = line_index
    equal(payload["report"]["counts"], dict(counts), "full result counts")
    equal(payload["report"]["status"], "PASS", "producer status")
    equal(payload["report"]["native_energy_or_task_gain"], False, "claim scope")
    return {"status": "PASS", "counts": dict(counts),
            "scope": "all admitted sources via independent complete cell endpoints",
            "protocol_sha256": protocol_sha256,
            "candidate_numerical_imports": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    result = audit_payload(load_payload(args.directory), args.protocol_sha256)
    (args.directory / "audit.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
