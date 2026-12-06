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
from raw_winograd_retention import Shape, frontier


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
        limitations=[
            "Conditional compact BF16 raw layout and uniform rectangular N-outer/K/column schedule; not optimal over all schedules or bank mappings.",
            "Two im2col memory placements remain alternatives, not confirmed architecture.",
            "Source halo reads, padded dense weight contexts and logical transform/vector counts are not target cycles or energy.",
            "Twelve conservative result planes, one current weight bank and declared control reserves; bank service, DMA overlap and general-memory DAG lifetime are unproved.",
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
        for line in (0, 131072):
            plans = frontier(shape, im2col_argument_bytes=line)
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
