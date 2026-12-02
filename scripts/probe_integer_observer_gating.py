#!/usr/bin/env python3
"""Replay dense/zero-gated integer observers on frozen native source blocks.

No receiving product or modified neural graph executes. The containing source
quantizer is replayed to expose its nonzero flag and fractional residual.
All integer states, flags, metadata and separate work ledgers are retained.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
import torch.nn.functional as functional

from array_evidence_audit import digest
from block_scale_formats import encode_fractional
from campaign_source_audit import verify_source
from paired_error_model import Geometry
from paired_integer_gating import predict as predict_gated
from paired_integer_observer import FORMATS, predict, prepare


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_integer_observer_gating.py",
    "paired_integer_gating.py",
    "paired_integer_observer.py",
    "paired_error_model.py",
    "block_scale_formats.py",
    "array_evidence_audit.py",
    "campaign_source_audit.py",
    "winograd_streaming.py",
    "winograd_reference.py",
    "zero_product_rows.py",
)


def probe(inputs, model, format):
    """Replay the current encoder, then compare actual dense/compacted states."""
    source = torch.from_numpy(inputs["source_fp32"])
    q, scale = torch.from_numpy(inputs["codes"]), torch.from_numpy(inputs["scales"])
    groups = functional.pad(source, (0, (-source.shape[-1]) % 256)).reshape(q.shape)
    encoded, current_scale, e, flags = encode_fractional(
        groups, "linear", return_nonzero=True
    )
    if not torch.equal(encoded, q) or not torch.equal(current_scale, scale):
        raise ValueError("frozen source code/scale differs from current encoder replay")
    geometry = Geometry(
        *(
            torch.from_numpy(model[key])
            for key in ("factor_delta", "factor_source", "residual_factor")
        ),
        torch.empty(0),
    )
    prepared = prepare(geometry, format)
    dense = predict(q, scale, e, prepared)
    sparse = predict_gated(q, scale, e, prepared, flags)
    arrays = {**prepared.tensors, "fractional_residual": e, "nonzero_groups": flags}
    for key in (
        "energy",
        "projection_accumulator",
        "residual_accumulator",
        "first_components",
        "second_components",
    ):
        actual, expected = getattr(sparse, key), getattr(dense, key)
        if not torch.equal(actual, expected):
            raise ValueError(f"compacted {key} differs from dense reference")
        arrays[key] = expected
    return {key: value.cpu().numpy() for key, value in arrays.items()}, {
        "dense_states_byte_identical": True,
        "coefficient_bits": prepared.coefficient_bits,
        "component_bits": prepared.component_bits,
        "coefficient_encoding": prepared.coefficient_encoding,
        "channels": prepared.channels,
        "source_shape": list(source.shape),
        "code_shape": list(q.shape),
        "dense_work": dense.work,
        "gated_work": sparse.work,
    }


@torch.inference_mode()
def run(campaign, output, formats):
    if (
        not formats
        or len(set(formats)) != len(formats)
        or any(x not in FORMATS for x in formats)
    ):
        raise ValueError("nonempty unique known integer formats required")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("committed clean sources required")
    parent = json.loads((campaign / "report.json").read_text())
    verify_source(parent, ROOT)
    if parent["kind"] != "paired-error-observer-probe":
        raise ValueError("complete native paired-observer inputs required")
    models = {
        (row["operator"], row["family"]): row
        for row in parent["rows"]
        if row["rank"] == 1 and row["format"] == "fp64"
    }
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1,
        "kind": "integer-observer-gating-probe",
        "status": "running",
        "experiments": {
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "dirty": False,
        },
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in SOURCES},
        "parent_report_sha256": digest(campaign / "report.json"),
        "checkpoint": parent["checkpoint"],
        "label_engine": parent["label_engine"],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "formats": formats,
        "rows": [],
        "limitations": [
            "Frozen native blocks, not modified full-graph trajectories or task accuracy",
            "No receiving product, calibration sample or output-error label is used",
            "Encoder normalization is replayed; E7 and flags reuse that replay, not an already free hardware signal",
            "Actual INT64 reference compaction has explicit gather/scatter costs; no chip traffic, timing or energy claim",
            "Component arrays and dense-layout zero buffers are retained for audit, not a proposed hardware storage schedule",
        ],
    }

    def save():
        (output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    save()
    try:
        for op in parent["operators"]:
            number = op["operator"]
            directory = output / f"operator{number:03d}"
            directory.mkdir()
            for record in op["families"]:
                family = record["family"]
                factor = models[(number, family)]
                ip = campaign / f"operator{number:03d}" / record["arrays"]
                mp = campaign / f"operator{number:03d}" / factor["arrays"]
                if (
                    digest(ip) != record["arrays_sha256"]
                    or digest(mp) != factor["arrays_sha256"]
                ):
                    raise ValueError("frozen source/factor container changed")
                with np.load(ip, allow_pickle=False) as archive:
                    inputs = dict(archive)
                with np.load(mp, allow_pickle=False) as archive:
                    model = dict(archive)
                for format in formats:
                    arrays, row = probe(inputs, model, format)
                    path = directory / f"{family}-{format}.npz"
                    np.savez_compressed(path, **arrays)
                    report["rows"].append(
                        {
                            "operator": number,
                            "layer": op["layer"],
                            "family": family,
                            "format": format,
                            "narrow_control": op["narrow_control"],
                            "input_arrays": str(ip.relative_to(campaign)),
                            "input_arrays_sha256": digest(ip),
                            "factor_arrays": str(mp.relative_to(campaign)),
                            "factor_arrays_sha256": digest(mp),
                            "arrays": str(path.relative_to(output)),
                            "arrays_sha256": digest(path),
                            **row,
                        }
                    )
                    save()
            print(
                f"operator {number}: dense/compacted integer states preserved",
                flush=True,
            )
    except Exception as error:
        report.update(status="failed", failure=f"{type(error).__name__}: {error}")
        save()
        raise
    report["status"] = "complete"
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--formats", nargs="+", default=["ipot8-r12", "int8-r12"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.campaign, args.output, args.formats)


if __name__ == "__main__":
    main()
