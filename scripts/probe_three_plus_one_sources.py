"""Screen current coordinate-outlier isolation without weights or matrix products.

Reuses hash-bound captured BF16 decoder patches. SSE is offline evaluation,
never policy input. The inverse schedule, physical traffic and final network
quality are deliberately not inferred from source reconstruction statistics.
"""

import argparse
import gzip
from io import TextIOWrapper
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_sources import patches
from inverse_axis_scale_sharing import shared, select
from raw_winograd_frontends import transform
from three_plus_one_scales import isolate

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "three_plus_one_scales.py",
    "inverse_axis_scale_sharing.py",
    "frozen_spatial_sources.py",
    "raw_winograd_frontends.py",
    "winograd_input_encoding.py",
    "winograd_error_observer.py",
    "winograd_precision_control.py",
    "winograd_reference.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
)


def metrics(values, encoding):
    reconstructed = encoding.codes.astype(np.float32) * encoding.steps[..., None]
    error = reconstructed.astype(np.float64) - values.astype(np.float64)
    return dict(
        codes=array_identity(encoding.codes),
        steps=array_identity(encoding.steps),
        source_sse=float(np.square(error).sum()),
        per_coordinate_sse=np.square(error).sum((1, 2)).tolist(),
        maximum_absolute_error=float(np.abs(error).max()),
    )


def controls(values, axis):
    base, full = shared(values, "coordinate"), shared(values, axis)
    yield "coordinate", base, None
    yield "full", full, None
    for ratio in (2, 4):
        selected, decision = select(values, base, full, axis=axis, ratio=ratio)
        yield (
            f"range{ratio}",
            selected,
            dict(
                shared_groups=decision["shared_groups"],
                decision_groups=decision["eligible_groups"],
            ),
        )
    for name, fixed, ratio in (
        ("top", None, None),
        *((f"fixed{i}", i, None) for i in range(4)),
        ("hybrid2", None, 2),
        ("hybrid4", None, 4),
    ):
        encoding, decision = isolate(values, axis=axis, index=fixed, ratio=ratio)
        yield (
            name,
            encoding,
            dict(
                outlier=decision["outlier"].tolist(),
                mode=decision["mode"].tolist(),
                outlier_counts=np.bincount(
                    decision["outlier"].ravel(), minlength=4
                ).tolist(),
                mode_counts=np.bincount(decision["mode"].ravel(), minlength=3).tolist(),
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.parent.read_text())
    if parent["status"] != "complete":
        raise ValueError("a complete historical frontend report is required")
    work = ROOT / parent["work_report"]
    if digest(work) != parent["work_report_sha256"]:
        raise ValueError("historical work report changed")
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **provenance,
        parent_sha256=digest(args.parent),
        work_report=parent["work_report"],
        work_report_sha256=digest(work),
        operators=[],
        groups=0,
        source_values=0,
        source_energy=0.0,
        controls={},
        limitations=[
            "Source reconstruction only: no weight checkpoint, product, changed network, hardware timing or energy result.",
            "All grids are offline controls. A deployed encoder must retain current values and encode only its chosen grid; selection and mode metadata are paid.",
            "Three-plus-one inverse scheduling and its buffer/add/multiply tradeoff are not implemented or validated by this screen.",
            "Generic outlier isolation, group quantization and scale factoring are not claimed novel.",
        ],
    )
    headers = args.output / "source-groups.jsonl.gz"
    with (
        headers.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
        TextIOWrapper(compressed, encoding="utf8") as stream,
    ):
        for identity, data in patches(ROOT, work):
            historical = parent["operators"][len(report["operators"])]
            assert all(historical[k] == v for k, v in identity.items())
            old = next(
                f for f in historical["frontends"] if f["key"] == "fp32-horizontal"
            )
            values = transform(data, "fp32-horizontal").values
            assert array_identity(values) == old["source_transform_identity"]
            report["source_values"] += values.size
            report["source_energy"] += float(np.square(values.astype(np.float64)).sum())
            for start in range(0, values.shape[-1], 256):
                current = values[:, :, start : start + 256]
                entry = dict(
                    operator=len(report["operators"]), channel_start=start, axes={}
                )
                for axis in ("row", "column"):
                    records = entry["axes"][axis] = {}
                    for name, encoding, decision in controls(current, axis):
                        record = metrics(current, encoding)
                        if decision is not None:
                            record["decision"] = decision
                        records[name] = record
                        total = report["controls"].setdefault(
                            f"{axis}/{name}", dict(source_sse=0.0)
                        )
                        total["source_sse"] += record["source_sse"]
                        if decision is not None:
                            for key in ("outlier_counts", "mode_counts"):
                                if key in decision:
                                    total[key] = (
                                        np.asarray(
                                            total.get(key, [0] * len(decision[key]))
                                        )
                                        + decision[key]
                                    ).tolist()
                stream.write(
                    json.dumps(entry, separators=(",", ":"), allow_nan=False) + "\n"
                )
                report["groups"] += 1
            report["operators"].append(dict(**identity, shape=list(values.shape)))
            print("THREE_PLUS_ONE_SOURCE", len(report["operators"]), flush=True)
    if len(report["operators"]) != len(parent["operators"]):
        raise ValueError("historical operator coverage differs")
    for total in report["controls"].values():
        total["source_relative_l2"] = float(
            np.sqrt(total["source_sse"] / report["source_energy"])
        )
    report.update(
        status="complete", headers=headers.name, headers_sha256=digest(headers)
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
