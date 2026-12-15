"""Preserve the complete frozen receiver-scope diagnostic, including negatives."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import platform
import struct
import subprocess
import sys

from whole_receiver_bounds import encode, fixed, frame_bounds, gram, limits, power_two, rayleigh
from whole_receiver_data import FORMAT, INPUT, load, synthetic
from whole_receiver_proposals import jacobi, panel_vectors


ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple("scripts/" + name + ".py" for name in (
    "whole_receiver_data", "whole_receiver_bounds", "whole_receiver_proposals",
    "probe_whole_receiver_scope", "audit_whole_receiver_scope",
    "check_whole_receiver_scope", "research_log_capsule",
)) + (".github/workflows/whole-receiver-scope.yml",)


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def words(matrix: list[list[float]]) -> list[list[str]]:
    return [[struct.pack(">d", value).hex() for value in row] for row in matrix]


def analyze(name, matrix, panel_rows):
    n, k = len(matrix), len(matrix[0])
    w, exponent = fixed(matrix)
    panels = [gram(w[start:start + panel_rows]) for start in range(0, n, panel_rows)]
    g = [[sum(p[i][j] for p in panels) for j in range(k)] for i in range(k)]
    frame, sweeps = jacobi(g)
    certificate = frame_bounds(g, exponent, frame)
    saved_probes, records = [], []
    for index, panel in enumerate(panels):
        vectors = panel_vectors(panel)
        saved_probes.append(words(vectors))
        lower = max(rayleigh(panel, exponent, v) for v in vectors)
        upper = Fraction(limits(panel)[1]) * power_two(2 * exponent)
        records.append({"panel": index, "row_begin": index * panel_rows,
                        "row_end": min((index + 1) * panel_rows, n),
                        "lambda_max_lower": encode(lower),
                        "lambda_max_upper": encode(upper)})
    sum_lower = sum((Fraction(int(r["lambda_max_lower"][0]),
                              int(r["lambda_max_lower"][1])) for r in records), Fraction())
    sum_upper = sum((Fraction(int(r["lambda_max_upper"][0]),
                              int(r["lambda_max_upper"][1])) for r in records), Fraction())
    full_upper = (Fraction(*map(int, certificate["lambda_upper"]))
                  if certificate["frame_accepted"] else None)
    strict = full_upper is not None and full_upper < sum_lower
    result = {
        "case": name, "n": n, "k": k, "panel_rows": panel_rows,
        "panels": records, "weight_exponent": exponent, "frame": certificate,
        "gram_integer_sha256": sha256(json.dumps(g, separators=(",", ":")).encode()).hexdigest(),
        "trace": encode(Fraction(sum(g[i][i] for i in range(k))) * power_two(2 * exponent)),
        "sum_panel_lower": encode(sum_lower), "sum_panel_upper": encode(sum_upper),
        "strict_global_envelope_gain": strict,
        "unit_source_sse_budget_witness": encode((full_upper + sum_lower) / 2) if strict else None,
        "offline_gram_product_terms": n * k * (k + 1) // 2,
        "native_ledger": None,
    }
    if name == "saved-expansion":
        result["native_ledger"] = {
            "scope": "conditional geometry only; native coefficient admission not established",
            "rows": 1, "output_panels": 6, "bf16_row_issues": 12, "fp8_row_issues": 6,
            "bf16_padded_rhs_bytes": 393216, "fp8_padded_rhs_bytes": 196608,
            "raw_bf16_lhs_bytes": 384, "fp8_padded_lhs_bytes": 256,
            "argument_memory_bytes": 2097152, "result_memory_bytes": 2097152,
            "output_vector_bytes": 512, "general_memory_on_chip_bytes": 67108864,
        }
    return result, {"words": words(frame), "sweeps": sweeps}, saved_probes


def produce(directory: Path, protocol_sha256: str) -> dict:
    directory = directory.resolve()
    directory.relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    matrix, manifest = load(ROOT)
    cases = [("saved-expansion", matrix, 128), *synthetic()]
    records, frames, probes = [], {}, {}
    for name, values, panel_rows in cases:
        record, frame, vectors = analyze(name, values, panel_rows)
        records.append(record)
        frames[name], probes[name] = frame, vectors
    save(directory / "frame.json", frames)
    save(directory / "panel-probes.json", probes)
    report = {"format": FORMAT, "status": "COMPLETE", "cases": records,
              "reconstructed_sha256": manifest["metadata"]["reconstructed_identity"]["sha256"],
              "scope": "exact-real squared receiving error for stored reconstructed W8; no activation, task, native timing or energy result"}
    save(directory / "report.json", report)
    save(directory / "metadata.json", {
        "format": FORMAT, "protocol_sha256": protocol_sha256,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES},
        "input_sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                         for path in sorted((ROOT / INPUT).iterdir()) if path.is_file()},
        "frame_sha256": sha256((directory / "frame.json").read_bytes()).hexdigest(),
        "panel_probes_sha256": sha256((directory / "panel-probes.json").read_bytes()).hexdigest(),
        "python": sys.version, "platform": platform.platform(),
        "numerical_execution": "hosted standard-library CPU",
    })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    report = produce(args.output, args.protocol_sha256)
    print(json.dumps({"status": report["status"], "cases": len(report["cases"]),
                      "scope": report["scope"]}))


if __name__ == "__main__":
    main()
