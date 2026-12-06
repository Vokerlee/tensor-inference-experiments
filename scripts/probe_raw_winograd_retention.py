"""Conditional full-layer rectangular geometry for the verified raw cache.

No numerical kernels, new model, hardware clocks or energy are measured. Inspect
all rectangular tile sizes under a declared N-outer schedule and two alternative
im2col-memory placements. Bank packing and full graph residency remain open.
"""

import argparse
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from raw_winograd_retention import RESULT_MODELS, Shape, frontier


ROOT = Path(__file__).resolve().parents[1]


def verify_retirement(source, source_path, proof_path):
    """Check linkage/coverage of the executed evidence, not re-execute its proof."""
    proof = json.loads(proof_path.read_text())
    assert proof["status"] == "complete" and proof["experiments"]["dirty"] is False
    assert proof["source_report_sha256"] == digest(source_path)
    for name in ("winograd_online_scatter.py", "raw_winograd_receiver.py"):
        assert proof["source_sha256"][name] == digest(ROOT / "scripts" / name)
    assert len(proof["operators"]) == len(source["operators"]) == 48
    for checked, original in zip(proof["operators"], source["operators"]):
        for key in (
            "capture",
            "layer",
            "source_arrays_sha256",
            "weight_fp32_sha256",
            "bias_fp32_sha256",
        ):
            assert checked[key] == original[key]
        expected = next(
            c for c in original["cases"] if c["key"] == "fp32-horizontal/scatter"
        )
        assert checked["output_identity"] == expected["output_identity"]
        front = next(f for f in original["frontends"] if f["key"] == "fp32-horizontal")
        windows = front["groups"][0]["source_codes"]["shape"][1]
        outputs = original["weight_shape"][0]
        panels = (outputs + 127) // 128
        assert checked["per_panel_retained_bytes"] == [
            24 * windows * min(128, outputs - n) for n in range(0, outputs, 128)
        ]
        assert checked["maximum_retired_vector_bytes"] == 4 * min(128, outputs)
        assert (
            checked["vector_retirements"]
            == len(front["groups"]) * 16 * windows * panels
        )
        assert (
            checked["scalar_additions"]
            == front["receiver"]["early_inverse_logical_scalar_additions"]
        )
    return dict(
        report=str(proof_path.resolve().relative_to(ROOT)), sha256=digest(proof_path)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--result-model", choices=(*RESULT_MODELS, "both"), default="conservative12"
    )
    parser.add_argument("--retirement-proof", type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "raw_winograd_retention.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    models = RESULT_MODELS if args.result_model == "both" else (args.result_model,)
    if "online6" in models and args.retirement_proof is None:
        parser.error(
            "online6 requires --retirement-proof from the completed frozen replay"
        )
    retirement = (
        verify_retirement(source, args.source, args.retirement_proof)
        if args.retirement_proof
        else None
    )
    work_path = ROOT / source["work_report"]
    assert digest(work_path) == source["work_report_sha256"]
    work = json.loads(work_path.read_text())
    captures = []
    for entry in work["captures"]:
        path = ROOT / entry["report"]
        assert digest(path) == entry["sha256"]
        captures.append(json.loads(path.read_text()))
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        work_report=str(work_path.relative_to(ROOT)),
        work_report_sha256=digest(work_path),
        capture_reports=[
            dict(report=e["report"], sha256=e["sha256"]) for e in work["captures"]
        ],
        operators=[],
        result_models=list(models),
        retirement_proof=retirement,
        limitations=[
            "Conditional compact BF16 raw layout and uniform rectangular N-outer/K/column schedule; not optimal over all schedules or bank mappings.",
            "Two im2col memory placements remain alternatives, not confirmed architecture.",
            "Source halo reads, padded dense weight contexts and logical transform/vector counts are not target cycles or energy.",
            "Separate conservative twelve-plane and executed six-plane-plus-vector controls; bank service, DMA overlap and general-memory DAG lifetime are unproved.",
            "Standalone full-residency size only tests that particular arrangement; streaming/spilling may avoid it. No full-network feasibility or energy result.",
        ],
    )
    assert len(captures) == 2
    for old in captures[0]["operators"]:
        other = next(o for o in captures[1]["operators"] if o["layer"] == old["layer"])
        assert (
            old["input_shape"] == other["input_shape"]
            and old["output_shape"] == other["output_shape"]
        )
        batch, channels, height, width = old["input_shape"]
        out_batch, outputs, out_h, out_w = old["output_shape"]
        assert batch == out_batch == 1 and (height, width) == (out_h, out_w)
        shape = Shape(height, width, channels, outputs)
        alternatives = []
        for model in models:
            for line in (0, 131072):
                plans = frontier(shape, im2col_argument_bytes=line, result_model=model)
                assert plans["frontier"]
                standalone = (
                    plans["full_general_source_bytes"]
                    + plans["full_fp32_output_bytes"]
                    + plans["prepared_padded_weight_bytes"]
                )
                plans.update(
                    standalone_full_residency_bytes=standalone,
                    standalone_full_residency_fits64mib=standalone <= 64 * 1024**2,
                )
                alternatives.append(plans)
        report["operators"].append(dict(layer=old["layer"], alternatives=alternatives))
        save_report(output / "report.json", report)
        print(
            f"geometry {len(report['operators'])}: {old['layer']}, both placement frontiers complete",
            flush=True,
        )
    assert len(report["operators"]) == 24
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
