"""Preserve native normalization traces and complete receiving outputs."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import platform
import struct
import subprocess
import sys
import zipfile

from balanced_fp8_residuals import PARENT, PARENT_SHA
from normalized_fp8_sources import FORMAT, FRAME_COLUMNS, source_record
from whole_receiver_bounds import encode, fixed, power_two
from whole_receiver_data import load


ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple("scripts/" + name + ".py" for name in (
    "normalized_fp8_sources", "probe_normalized_fp8", "audit_normalized_fp8",
    "check_normalized_fp8", "balanced_fp8_residuals", "audit_balanced_fp8",
    "whole_receiver_data", "whole_receiver_bounds", "audit_whole_receiver_scope",
    "research_log_capsule",
)) + (".github/workflows/normalized-fp8.yml",)
SCOPE = ("declared FP32 LayerNorm and BF16-store producer; exact-real saved W8 receiver; "
         "not trained-layer reachability, native receiving arithmetic or task quality")


def save(path, data):
    path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


def evaluate():
    matrix, manifest = load(ROOT)
    assert sha256((ROOT / PARENT).read_bytes()).hexdigest() == PARENT_SHA
    with zipfile.ZipFile(ROOT / PARENT) as archive:
        frames = json.loads(archive.read("frame.json"))
        parent = json.loads(archive.read("report.json"))
        assert json.loads(archive.read("audit.json"))["status"] == "PASS"
    assert parent["reconstructed_sha256"] == manifest["metadata"]["reconstructed_identity"]["sha256"]
    frame = [[struct.unpack(">d", bytes.fromhex(word))[0] for word in row]
             for row in frames["saved-expansion"]["words"]]
    q, _ = fixed(frame)
    w, exponent = fixed(matrix)
    base = [1] * 96 + [-1] * 96
    coarse = [128 * sum(a * b for a, b in zip(row, base, strict=True)) for row in w]
    diagonal = sum(value * value for row in w for value in row) * power_two(2 * exponent - 14)
    bounds = parent["cases"][0]["frame"]
    sources, output_rows, losses = [], [], []
    for column in FRAME_COLUMNS:
        signs = [1] * 192
        for start in (0, 96):
            order = sorted(range(start, start + 96), key=lambda i: (q[i][column], i))
            for index in order[:48]:
                signs[index] = -1
        record = source_record(signs)
        fine = [sum(a * b for a, b in zip(row, record["source_units_1_over_128"][:192], strict=True))
                for row in w]
        error = [a - b for a, b in zip(coarse, fine, strict=True)]
        loss = sum(value * value for value in error) * power_two(2 * exponent - 14)
        sse = power_two(-14) * 192
        name = f"column-{column}"
        record.update({
            "name": name, "direction_column": column,
            "reconstructed_units_1_over_128": [128 * b for b in base] + [0] * 64,
            "residual_units_1_over_128": signs + [0] * 64,
            "receiving_sse": encode(loss),
            "receiver_diagonal_residual_energy": encode(diagonal),
            "global_scalar_interval": [encode(sse * Fraction(*map(int, bounds[key])))
                                       for key in ("lambda_lower", "lambda_upper")],
        })
        sources.append(record)
        output_rows.append({"name": name, "fine_units": fine, "error_units": error})
        losses.append(loss)
    contrast = losses[0] != losses[1]
    beta = sum(losses) / 2 if contrast else None
    report = {
        "format": FORMAT, "status": "COMPLETE", "n": 768, "k": 192,
        "physical_k": 256, "selected_columns": list(FRAME_COLUMNS),
        "sources": sources,
        "reconstructed_sha256": manifest["metadata"]["reconstructed_identity"]["sha256"],
        "producer_fixes_sources": all(row["producer"]["fixes_source_words"] for row in sources),
        "same_listed_statistics": sources[0]["statistics"] == sources[1]["statistics"],
        "same_quantized_codes": sources[0]["fp8_codes"] == sources[1]["fp8_codes"],
        "unequal_receiving_losses": contrast,
        "budget_witness": encode(beta) if beta is not None else None,
        "fp8_feasible_at_witness": [loss <= beta for loss in losses] if beta is not None else None,
        "scope": SCOPE,
    }
    return report, {"common_exponent": exponent - 7, "coarse_units": coarse, "sources": output_rows}


def produce(directory, protocol):
    directory = directory.resolve()
    directory.relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    report, outputs = evaluate()
    save(directory / "report.json", report)
    save(directory / "outputs.json", outputs)
    inputs = [PARENT, *[path.relative_to(ROOT)
                        for path in sorted((ROOT / "data/whole-receiver-scope-20261215").iterdir())]]
    save(directory / "metadata.json", {
        "format": FORMAT, "protocol_sha256": protocol,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES},
        "input_sha256": {str(path): sha256((ROOT / path).read_bytes()).hexdigest() for path in inputs},
        "parent_sha256": PARENT_SHA, "python": sys.version, "platform": platform.platform(),
        "numerical_execution": "hosted standard-library CPU",
    })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    report = produce(args.output, args.protocol_sha256)
    print(json.dumps({key: report[key] for key in (
        "status", "producer_fixes_sources", "unequal_receiving_losses",
        "same_listed_statistics", "same_quantized_codes")}))


if __name__ == "__main__":
    main()
