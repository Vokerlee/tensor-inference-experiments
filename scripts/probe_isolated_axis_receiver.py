"""Evaluate isolated-axis grids and matched inverse layouts on frozen operators.

Each grid executes its CPU INT8 products once and fans returns to three inverse
collectors. No product selects a grid or retirement layout. Save statistics and
identities only. Frozen local quality and host timing are not whole-model or
target-energy measurements.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest, round_bf16
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from isolated_axis_receiver import MODES, prepare_shared, replay_many
from probe_raw_winograd_frontends import SOURCES as FRONTEND_SOURCES
from probe_spatial_digit_quality import error_record

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "isolated_axis_receiver.py",
            "isolated_axis_scatter.py",
            "three_plus_one_scales.py",
            "axis_batch_receiver.py",
            "batched_axis_scatter.py",
            "axis_scaled_scatter.py",
            "inverse_axis_scale_sharing.py",
            "post_control_batch_dots.py",
            "producer_batch_receiver.py",
            "winograd_online_scatter.py",
            *FRONTEND_SOURCES,
        )
    )
)


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def historical_axis(report):
    """The first column campaign predates the explicit axis field."""
    declared = report.get("axis")
    inferred = []
    for axis in ("row", "column"):
        required = {"weight-" + axis, axis + "-early"}
        if report["operators"] and all(
            required <= op["cases"].keys() for op in report["operators"]
        ):
            inferred.append(axis)
    if len(inferred) != 1 or (declared is not None and declared != inferred[0]):
        raise ValueError(
            "historical case names do not establish a unique matching axis"
        )
    return inferred[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--axis", choices=("row", "column"), required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if len(args.modes) != len(set(args.modes)):
        parser.error("unique modes required")
    provenance = source_provenance(ROOT, SOURCES)
    parent, historical = load(args.parent), load(args.historical)
    assert parent["status"] == historical["status"] == "complete"
    assert historical_axis(historical) == args.axis
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **provenance,
        axis=args.axis,
        modes=list(args.modes),
        parent_sha256=digest(args.parent),
        historical_sha256=digest(args.historical),
        operators=[],
        limitations=[
            "Frozen48 operators/two old inputs, not a complete changed decoder, population quality or energy measurement.",
            "Prepared weights share the inverse axis for every policy; coarse-weight error remains. Independent-coordinate weights are an earlier separate control.",
            "Each configured grid executes existing products once, reused by three numerical retirement controls. No extra matrix product decides a mode.",
            "Six/seven retained main planes and scalar work are semantic costs, not a physical allocation, bank schedule, target clock or energy result.",
            "Reference materializes transformed values and alternative grids. Current observer, buffering, encoding, mode tags and ports remain additional costs.",
        ],
    )
    for identity, data, weight, bias in operators(ROOT, work):
        old = historical["operators"][len(report["operators"])]
        assert all(old[k] == v for k, v in identity.items())
        prepared = prepare_shared(weight, bias, axis=args.axis)
        entry = dict(**identity, shape=list(data["patches"].shape), cases={})
        for mode in args.modes:
            layouts = replay_many(data["patches"], prepared, mode=mode)
            early = layouts["early"].output
            old_key = {
                "weight-axis": "weight-" + args.axis,
                "axis-late": args.axis + "-early",
            }.get(mode)
            if old_key is not None:
                assert array_identity(early) == old["cases"][old_key]["output_identity"]
            records = {}
            for name, result in layouts.items():
                metrics, regions = error_record(result.output, data["reference_fp64"])
                delta, _ = error_record(result.output, early)
                records[name] = dict(
                    output_identity=array_identity(result.output),
                    metrics=metrics,
                    per_region_sse=regions.tolist(),
                    difference_from_early=delta,
                    changed_bf16_words=int(
                        np.count_nonzero(
                            round_bf16(result.output).view(np.uint32)
                            != round_bf16(early).view(np.uint32)
                        )
                    ),
                    work=result.work,
                )
            entry["cases"][mode] = dict(
                grids=list(layouts["early"].source_statistics),
                layouts=records,
                historical_early_exact=old_key is not None,
            )
        report["operators"].append(entry)
        save_report(args.output / "report.json", report)
        print("ISOLATED_OPERATOR", args.axis, len(report["operators"]), flush=True)
    assert len(report["operators"]) == len(historical["operators"]) == 48
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
