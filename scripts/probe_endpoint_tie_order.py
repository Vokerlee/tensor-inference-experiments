"""Preserve all finite scalar cells and small universal receiver-order checks."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys

from endpoint_tie_cells import code_cells, exhaustive_minima, scalar_records
from endpoint_tie_order import (
    CONTEXTS, FORMAT, MAXIMUM_WORD, POLICIES, UNIT_EXPONENT, predicted_order,
    receivers,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "scripts/endpoint_tie_order.py", "scripts/endpoint_tie_cells.py",
    "scripts/probe_endpoint_tie_order.py", "scripts/audit_endpoint_tie_order.py",
    "scripts/check_endpoint_tie_order.py", "scripts/research_log_capsule.py",
    ".github/workflows/endpoint-tie-order.yml",
)


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n")


def produce(directory: Path, protocol_sha256: str) -> dict:
    directory = directory.resolve()
    directory.relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "format": FORMAT, "protocol_sha256": protocol_sha256,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCES},
        "python": sys.version, "platform": platform.platform(),
        "unit_exponent": UNIT_EXPONENT, "maximum_word": MAXIMUM_WORD,
        "weight_convention": "integer numerator matrix / positive denominator",
        "contrast_convention": "integer numerator * 2**-266 / denominator**2",
        "minimum_columns": ["case_index", "anchor", "cell_indices",
                            "source_words", "contrast_numerator"],
        "scalar_columns": ["word", "coarse_code", "fine_code"],
        "scope": "finite native operands, real receiving error; not device timing",
    }
    save(directory / "metadata.json", metadata)
    groups, cases = [], []
    counts = Counter()
    line_index = 0
    with (directory / "minima.jsonl").open("w") as stream:
        for precision in range(3, 9):
            policies = ("COHERENT",) if precision == 3 else POLICIES
            for policy in policies:
                records = scalar_records(precision, policy)
                cells = code_cells(records)
                groups.append({"precision": precision, "policy": policy,
                               "records": [[r["word"], r["coarse"], r["fine"]]
                                           for r in records], "cells": cells})
                counts["scalar_words"] += len(records)
                counts["scalar_cells"] += len(cells)
                for receiver in receivers(precision):
                    for context in CONTEXTS:
                        index = len(cases)
                        predicted, rows = predicted_order(receiver, precision,
                                                          policy, context)
                        minimum = None
                        best_record = None
                        start = line_index
                        for result in exhaustive_minima(receiver, cells, context):
                            value = int(result["contrast"])
                            if minimum is None or value < minimum:
                                minimum, best_record = value, line_index
                            record = [index, result["anchor"], result["cells"],
                                      result["source_words"], result["contrast"]]
                            stream.write(json.dumps(record, separators=(",", ":"))
                                         + "\n")
                            line_index += 1
                        if minimum is None:
                            raise ArithmeticError("empty universal source domain")
                        safe = minimum >= 0
                        cases.append({
                            "index": index, "precision": precision,
                            "policy": policy, "context": context,
                            "receiver": receiver.name,
                            "numerator": receiver.numerator,
                            "denominator": receiver.denominator,
                            "gram_numerator": receiver.gram_numerator(),
                            "class_rows": rows, "predicted_safe": predicted,
                            "universal_safe": safe,
                            "minimum_contrast": str(minimum),
                            "minimum_record": best_record,
                            "records_begin": start, "records_end": line_index,
                        })
                        counts["cases"] += 1
                        counts["safe" if safe else "unsafe"] += 1
                        counts["class_mismatches"] += int(predicted != safe)
    save(directory / "scalars.json", groups)
    save(directory / "cases.json", cases)
    counts["cell_minima"] = line_index
    if counts["cases"] != 264:
        raise ArithmeticError("the frozen case coverage changed")
    report = {"format": FORMAT, "status": "PASS" if not counts["class_mismatches"]
              else "FAIL", "counts": dict(counts), "numerical_execution": "hosted",
              "scope": metadata["scope"], "native_energy_or_task_gain": False}
    save(directory / "report.json", report)
    if counts["class_mismatches"]:
        raise ArithmeticError("a proposed receiver class disagrees with full cells")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    if len(args.protocol_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in args.protocol_sha256):
        parser.error("a lowercase SHA256 digest is required")
    print(json.dumps(produce(args.output, args.protocol_sha256), sort_keys=True))


if __name__ == "__main__":
    main()
