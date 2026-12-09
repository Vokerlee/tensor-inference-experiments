"""Replay saved linear geometries to bound extra cross-request weight reuse."""

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

from experiment_evidence import source_provenance
from weight_reuse_opportunity import (
    MatrixShape, logical_payload, panel_payload, streamed_weight_payload, summarize,
)

ROOT = Path(__file__).resolve().parents[1]
SCOPE = Path("reports/statistics/2026-12-01-diffusion-decoder-scope")
SOURCES = tuple(SCOPE / name / "report.json.gz" for name in (
    "sana-sprint-1024-denoiser-decoder-scope-20261201",
    "sana-sprint-256-denoiser-decoder-scope-20261201",
    "wan-denoiser-decoder-scope-20261201",
))
LTX = Path("models/ltx-video-097-decoder/last-projection-scope-2026-12-02.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    provenance = source_provenance(ROOT, ("weight_reuse_opportunity.py", Path(__file__).name,
                                         "experiment_evidence.py", "array_evidence_audit.py"))
    destination.mkdir(parents=True, exist_ok=False)
    original, source_hashes, captures = {}, {}, []
    for path in (*SOURCES, LTX):
        raw = (ROOT / path).read_bytes()
        source_hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        original[str(path)] = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    for path in SOURCES:
        profile = original[str(path)]
        assert profile["status"] == "complete" and not profile["checkpoint"]["weights_loaded"]
        captures.append({"key": path.parent.name, "source": str(path),
                         "scope": "all recorded denoiser Linear calls, not the complete pipeline",
                         "latent_shape": profile["latent_shape"],
                         "matrix_convolution_macs": profile["denoiser"]["matrix_and_convolution_macs"],
                         "linears": [{"name": row["name"], "shape": asdict(MatrixShape.from_linear(row))}
                                     for row in profile["denoiser"]["linear_calls"]]})
    for profile in original[str(LTX)]["records"]:
        records = []
        for name, shape in profile["example_shapes"].items():
            count = profile["projection_counts"][name]
            records.extend({"name": f"{name}.{index}",
                            "shape": asdict(MatrixShape(shape["M"], shape["K"], shape["N"]))}
                           for index in range(count))
        captures.append({"key": f"ltx-{profile['frames']}x{profile['height']}x{profile['width']}-g{profile['guidance_batch']}",
                         "source": str(LTX), "scope": "three final-projection families only",
                         "matrix_convolution_macs": profile["denoiser_macs_per_call"], "linears": records})
    outputs = []
    for capture in captures:
        for width in (2, 1):
            records = []
            for row in capture["linears"]:
                shape = MatrixShape(**row["shape"])
                panel = panel_payload(shape, width, requests=4,
                                      argument_bytes=2 * 1024**2, result_bytes=2 * 1024**2)
                records.append({**row,
                    "logical": logical_payload(shape, width, requests=4),
                    "panel": panel,
                    "k_outer": streamed_weight_payload(shape, width, requests=4,
                                                       row_capacity=panel["row_capacity"])})
            short = [row for row in records if row["shape"]["rows"] <= 4]
            total_weights = sum(row["logical"]["weight_bytes_per_call"] for row in records)
            short_weights = sum(row["logical"]["weight_bytes_per_call"] for row in short)
            short_macs = sum(row["shape"]["rows"] * row["shape"]["contraction"] * row["shape"]["columns"] for row in short)
            outputs.append({**capture, "operand_bytes": width, "requests": 4, "records": records,
                            "logical": summarize(records, "logical"), "panel": summarize(records, "panel"),
                            "k_outer_comparison": {
                                "programming_saved": sum(row["k_outer"]["weight_programming_saved_against_pooled_resident"] for row in records),
                                "extra_partial_bytes": sum(row["k_outer"]["extra_partial_bytes_against_pooled_resident"] for row in records),
                                "largest_partial_reservation": max(row["k_outer"]["pooled_general_reservation_bytes"] for row in records)},
                            "small_m": {"calls": len(short), "weight_bytes": short_weights,
                                        "weight_fraction_of_linears": short_weights / total_weights,
                                        "macs": short_macs,
                                        "mac_fraction_of_denoiser": short_macs / capture["matrix_convolution_macs"]}})
    report = {"status": "complete", **provenance, "input_sha256": source_hashes,
              "argument_bytes": 2 * 1024**2, "result_bytes": 2 * 1024**2,
              "outputs": outputs,
              "scope": "Conditional logical, resident-panel and K-outer spill ledgers; no arrival simulation, readiness proof, quality, timing or energy."}
    (destination / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "complete", "captures": len(captures), "scenarios": len(outputs),
                      "summary": [{"key": row["key"], "operand_bytes": row["operand_bytes"],
                                   "panel_saved_fraction": row["panel"]["saved_fraction"],
                                   "logical_saved_fraction": row["logical"]["saved_fraction"],
                                   "k_outer": row["k_outer_comparison"],
                                   "small_m": row["small_m"]} for row in outputs]}))


if __name__ == "__main__":
    main()
