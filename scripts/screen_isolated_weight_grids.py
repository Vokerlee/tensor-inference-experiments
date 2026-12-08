"""Measure a stronger prepared-weight control without activations or products.

Isolating a weight coordinate is established finer scale granularity, not a new
weight quantizer. It may preserve the packed fixed-isolation geometry while
reducing the coarse-weight error floor. This screen does not execute that
receiver or establish output quality, energy, or physical storage costs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from inverse_axis_scale_sharing import shared
from three_plus_one_scales import isolate
from winograd_reference import transform_weights, transforms

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "frozen_spatial_inputs.py",
    "inverse_axis_scale_sharing.py",
    "three_plus_one_scales.py",
    "winograd_reference.py",
    "winograd_precision_control.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def reconstruction_error(values, encoded):
    error = encoded.codes.astype(np.float32) * encoded.steps[..., None] - values
    error = error.astype(np.float64)
    return dict(
        sse=float(np.square(error).sum()),
        coordinate_sse=np.square(error).sum(axis=(1, 2)).tolist(),
        maximum_absolute_error=float(np.abs(error).max(initial=0)),
        codes=array_identity(encoded.codes),
        steps=array_identity(encoded.steps),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.parent.read_text())
    if parent["status"] != "complete":
        raise ValueError("complete historical parent required")
    work = ROOT / parent["work_report"]
    if digest(work) != parent["work_report_sha256"]:
        raise ValueError("frozen operator manifest changed")
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        parent_sha256=digest(args.parent),
        operators=[],
        limitations=[
            "Prepared-weight reconstruction only; no activation statistics, matrix product, changed model or hardware energy is evaluated.",
            "Finer prepared-weight scale grouping is a stronger standard control, not a new quantization algorithm.",
            "Unequal isolated weight scales require a distinct compatible receiver. The current all-four-shared-weight receiver must reject them.",
            "Logical scale counts do not establish compressed physical metadata or free scale reads. Code payload is unchanged.",
        ],
    )
    seen = set()
    for identity, _, weight, _bias in operators(ROOT, work):
        key = (identity["layer"], identity["weight_fp32_sha256"])
        if key in seen:
            continue
        seen.add(key)
        kernel = transform_weights(
            torch.from_numpy(weight), transforms(2, dtype=torch.float32)
        ).numpy()
        entry = dict(
            layer=identity["layer"],
            weight_fp32_sha256=identity["weight_fp32_sha256"],
            weight_shape=list(weight.shape),
            transformed_weight_energy=float(np.square(kernel.astype(np.float64)).sum()),
            groups=[],
        )
        for first in range(0, weight.shape[1], 256):
            values = np.ascontiguousarray(
                kernel[:, first : first + 256].transpose(0, 2, 1)
            )
            independent = reconstruction_error(values, shared(values, "coordinate"))
            for axis in ("row", "column"):
                encoded, _decision = isolate(values, axis=axis, index=1)
                entry["groups"].append(
                    dict(
                        channel_start=first,
                        axis=axis,
                        source_identity=array_identity(values),
                        code_payload_bytes=values.size,
                        logical_scale_counts={
                            "coarse": 4 * len(weight),
                            "isolate1": 8 * len(weight),
                            "coordinate": 16 * len(weight),
                        },
                        controls={
                            "coarse": reconstruction_error(
                                values, shared(values, axis)
                            ),
                            "isolate1": reconstruction_error(values, encoded),
                            "coordinate": independent,
                        },
                    )
                )
        report["operators"].append(entry)
        save_report(args.output / "report.json", report)
        print("WEIGHT_GRID", len(report["operators"]), entry["layer"], flush=True)
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
