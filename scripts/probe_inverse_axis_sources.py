"""Source-only F2 scale-sharing screen on existing modern decoder patches.

No checkpoint/weight is opened and no product, changed model or output error
is evaluated. Potential scale work assumes separately prepared weights share
the corresponding axis. All statistics and current-header decisions persist.
"""

import argparse
import gzip
from io import TextIOWrapper
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_sources import patches
from inverse_axis_scale_sharing import MODES, group_view, shared, select
from raw_winograd_frontends import transform

ROOT = Path(__file__).resolve().parents[1]
RATIOS = (1.0, 1.125, 1.25, 1.5, 2.0, 4.0, None)


def scale_vectors(active, mode):
    if mode == "coordinate":
        return int(active.sum())
    if mode in ("column", "row"):
        grouped = group_view(active, mode)
        return int(grouped[:, :, :3].any(-1).sum() + grouped[:, :, 1:].any(-1).sum())
    grid = active.reshape(4, 4, active.shape[1])
    return sum(
        int(grid[y : y + 3, x : x + 3].any((0, 1)).sum())
        for y in range(2)
        for x in range(2)
    )


def measure(values, encoding, base, *, potential_scales):
    reconstructed = encoding.codes.astype(np.float32) * encoding.steps[:, :, None]
    old = base.codes.astype(np.float32) * base.steps[:, :, None]
    delta = reconstructed.astype(np.float64) - values.astype(np.float64)
    active = np.any(values != 0, axis=-1)
    ratios = encoding.steps[active].astype(np.float64) / base.steps[active].astype(
        np.float64
    )
    return dict(
        codes=array_identity(encoding.codes),
        code_l1=np.abs(encoding.codes.astype(np.int16))
        .sum(-1, dtype=np.int32)
        .tolist(),
        steps=array_identity(encoding.steps),
        reconstruction=array_identity(reconstructed),
        source_sse=float(np.square(delta).sum()),
        source_energy=float(np.square(values.astype(np.float64)).sum()),
        per_coordinate_sse=np.square(delta).sum((1, 2)).tolist(),
        maximum_source_error=float(np.abs(delta).max(initial=0)),
        reconstruction_words_changed_from_coordinate=int(
            np.count_nonzero(reconstructed.view(np.uint32) != old.view(np.uint32))
        ),
        code_rows_zero=int((~np.any(encoding.codes != 0, axis=-1)).sum()),
        source_active_rows=int(active.sum()),
        potential_scale_vectors=potential_scales,
        active_step_ratio_quantiles=np.quantile(ratios, [0, 0.5, 0.9, 0.99, 1]).tolist()
        if len(ratios)
        else [],
    )


def add(total, record, panels):
    for key in (
        "source_sse",
        "source_energy",
        "reconstruction_words_changed_from_coordinate",
        "source_active_rows",
        "potential_scale_vectors",
    ):
        total[key] = total.get(key, 0) + record[key]
    total["potential_full_n_scale_vectors"] = (
        total.get("potential_full_n_scale_vectors", 0)
        + record["potential_scale_vectors"] * panels
    )
    total["groups"] = total.get("groups", 0) + 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    source = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "frozen_spatial_sources.py",
            "inverse_axis_scale_sharing.py",
            "raw_winograd_frontends.py",
            "winograd_precision_control.py",
            "winograd_input_encoding.py",
            "winograd_error_observer.py",
            "winograd_reference.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    parent = json.loads(a.parent.read_text())
    assert parent["status"] == "complete"
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    a.output.resolve().relative_to(ROOT / "results")
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **source,
        scope=__doc__,
        parent_sha256=digest(a.parent),
        work_sha256=digest(work),
        operators=[],
        groups=0,
        source_values=0,
        controls={},
        limitations=[
            "Only activation quantization and conditional arithmetic work; no weights, receiving products, changed neural outputs, chip clocks or energy.",
            "Integer inverse scaling also requires matching prepared-weight sharing. Current per-coordinate W8 scales do not supply this automatically.",
            "Range-only policy uses current steps/zero flags, not source SSE or future outputs. All fixed controls and global ratio thresholds are retained.",
            "Source zero gating is credited to the baseline. Coarse-quantization-created zeros are not credited to the admission/work estimate. Dense prepared weights remain an explicit assumption.",
            "Reference evaluates both grids to compare; deployed encoding must retain4K values, decide from headers, then encode once. Observer, buffering, mode tags, source/scale traffic and inverse-boundary rounding remain additional costs.",
        ],
    )
    details = a.output / "source-groups.jsonl.gz"
    with (
        details.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
        TextIOWrapper(compressed, encoding="utf8") as stream,
    ):
        for identity, data in patches(ROOT, work):
            old = parent["operators"][len(report["operators"])]
            assert all(old[k] == v for k, v in identity.items())
            historical = next(
                f for f in old["frontends"] if f["key"] == "fp32-horizontal"
            )
            values = transform(data, "fp32-horizontal").values
            assert array_identity(values) == historical["source_transform_identity"]
            panels = (old["weight_shape"][0] + 127) // 128
            for number, start in enumerate(range(0, values.shape[2], 256)):
                current = values[:, :, start : start + 256]
                fixed = {mode: shared(current, mode) for mode in MODES}
                base = fixed["coordinate"]
                before = historical["groups"][number]
                assert array_identity(base.codes) == before["source_codes"]
                assert array_identity(base.steps) == before["source_steps"]
                active = np.any(current != 0, axis=-1)
                record = dict(
                    operator=len(report["operators"]),
                    channel_start=start,
                    source_shape=list(current.shape),
                    source_identity=array_identity(current),
                    baseline_steps=base.steps.tolist(),
                    source_active=active.tolist(),
                    controls={},
                )
                for mode, encoding in fixed.items():
                    result = measure(
                        current,
                        encoding,
                        base,
                        potential_scales=scale_vectors(active, mode),
                    )
                    record["controls"][mode] = result
                for axis in ("column", "row"):
                    for ratio in RATIOS:
                        name = (
                            f"{axis}/ratio{ratio if ratio is not None else 'unbounded'}"
                        )
                        encoding, decision = select(
                            current, base, fixed[axis], axis=axis, ratio=ratio
                        )
                        decision["admitted"] = decision["admitted"].tolist()
                        record["controls"][name] = dict(
                            **measure(
                                current,
                                encoding,
                                base,
                                potential_scales=decision["potential_scale_vectors"],
                            ),
                            decision=decision,
                        )
                for name, result in record["controls"].items():
                    add(report["controls"].setdefault(name, {}), result, panels)
                stream.write(
                    json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
                )
                report["groups"] += 1
                report["source_values"] += current.size
            assert number + 1 == len(historical["groups"])
            report["operators"].append(
                dict(
                    **identity,
                    source_transform_identity=array_identity(values),
                    shape=list(values.shape),
                    output_panels=panels,
                    historical_source_grid_exact=True,
                )
            )
            print("SOURCE_OPERATOR", len(report["operators"]), flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        details=details.name,
        details_sha256=digest(details),
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(a.output / "report.json", report)


if __name__ == "__main__":
    main()
