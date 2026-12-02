#!/usr/bin/env python3
"""Derive conditional interface volumes for existing F2/F4/SFC controls.

Uses captured geometry only. It does not extrapolate sampled quality decisions
to a complete model or convert software runtime to hardware cycles.
"""

import argparse
from dataclasses import asdict
import json
from math import ceil
from pathlib import Path

from activation_pilot import ROOT, digest, revision, write_json
from winograd_mapping import BF16, INT8, Convolution, retention, transfer_capacity, work


FIELDS = (
    "input_vectors",
    "lhs_packet_capacity_bytes",
    "rhs_bytes_if_loaded_once_per_batch",
    "fp32_output_bytes_if_every_partial_emits",
    "lhs_rhs_output_capacity_sum",
)


def stages(shape, interface):
    return ceil(shape.channels / interface.reduction) * ceil(
        shape.outputs / interface.columns
    )


def volume(shape, interface, tile, rank, regions, batch, *, keep_weights=False):
    per_region = (4 // tile) ** 2
    counts = [batch] * (regions // batch) + (
        [regions % batch] if regions % batch else []
    )
    totals = dict.fromkeys(FIELDS, 0)
    for count in counts:
        record = transfer_capacity(
            interface, tile, count, rank=rank, tiles_per_region=per_region
        )
        for field in FIELDS:
            totals[field] += record[field]
    if keep_weights:
        one = transfer_capacity(
            interface, tile, 1, rank=rank, tiles_per_region=per_region
        )
        removed = (
            totals["rhs_bytes_if_loaded_once_per_batch"]
            - one["rhs_bytes_if_loaded_once_per_batch"]
        )
        totals["rhs_bytes_if_loaded_once_per_batch"] -= removed
        totals["lhs_rhs_output_capacity_sum"] -= removed
    return {name: value * stages(shape, interface) for name, value in totals.items()}


def generate(report_path, output):
    source = json.loads(report_path.read_text())
    if (
        source["status"] != "complete"
        or source["kind"] != "verified-bilinear-family-probe"
    ):
        raise ValueError("complete declared bilinear control probe required")
    if revision(ROOT)["dirty"]:
        raise ValueError("clean committed mapping source required")
    records = []
    for operator in source["operators"]:
        batch, outputs, height, width = operator["output_shape"]
        if height % 4 or width % 4:
            raise ValueError("matching complete4x4 output regions required")
        shape = Convolution(batch, height, width, operator["input_shape"][1], outputs)
        regions = batch * height * width // 16
        narrow = operator["shape_only_bf16_f4_preferred_to_int8_f2"]
        plans = {
            "shape_baseline": (BF16, 4, 6) if narrow else (INT8, 2, 4),
            "sfc4_int8": (INT8, 4, 7),
        }
        for name, (interface, tile, rank) in plans.items():
            counts = work(shape, interface, tile, rank=rank)
            for block in (16, 32, 64, 96, 128, 256):
                actual = min(block, regions)
                for keep in (False, True):
                    result = volume(
                        shape, interface, tile, rank, regions, block, keep_weights=keep
                    )
                    if result["input_vectors"] != counts["issued_vectors"]:
                        raise ValueError("batch/source-tail work differs")
                    memory = retention(
                        interface, tile, actual * (4 // tile) ** 2, 1, rank=rank
                    )
                    all_weights = retention(
                        interface, tile, actual * (4 // tile) ** 2, rank**2, rank=rank
                    )
                    records.append(
                        {
                            "layer": operator["layer"],
                            "shape": asdict(shape),
                            "plan": name,
                            "common4x4_regions": regions,
                            "maximum_regions_per_batch": block,
                            "weight_loading": (
                                "once for all M batches" if keep else "once per M batch"
                            ),
                            "conditional_full_interface_volume": result,
                            "one_plane_payload_retention": memory,
                            "all_planes_payload_retention": all_weights,
                            "layer_work": counts,
                        }
                    )
    report = {
        "schema": 1,
        "status": "complete",
        "kind": "bilinear-interface-volume-screen",
        "experiments": revision(ROOT),
        "source_report_sha256": digest(report_path),
        "source_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                Path(__file__).name,
                "winograd_mapping.py",
                "activation_pilot.py",
            )
        },
        "records": records,
        "limitations": [
            "Geometry-only uniform mode controls; does not apply sampled oracle acceptance fractions to a whole model",
            "Counts full K/N interface slots including padding; gating, source broadcast and actual SRAM transactions are unspecified",
            "Once-for-all weight loading is an optimistic residency alternative, not a proved schedule",
            "Output volume assumes all core partials emit FP32 before the inverse; output cadence is unknown",
            "Retention excludes metadata, raw/source line buffers, queues and allocator overhead; payload fit is necessary only",
            "Separable inverse first-stage storage does not prove in-place retirement, rounding equivalence or overlap",
            "No energy or cycle prediction; complete transforms, packing, observer and inverse-state traffic remain unpriced",
        ],
    }
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = generate(args.report, args.output)
    print(len(result["records"]), "conditional geometry records")


if __name__ == "__main__":
    main()
