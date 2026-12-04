"""Cross-coordinate scale-sharing control on retained Winograd sources.

Established block-floating grouping, current linear ranges and ties-to-even
rounding are used. Potential zeros and source RMS do not establish receiving
error, actual gating, target throughput or energy.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from archive_selective_reference_evidence import attachment_paths
from archive_statistics import verify
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(source, bits, group, plane_group):
    """Count one current scale per coordinate-cluster/row/K group in FP64."""
    source = np.asarray(source, dtype=np.float64)
    if (
        source.ndim != 3
        or min(source.shape) < 1
        or not np.isfinite(source).all()
        or bits not in (4, 6, 8)
        or group not in (128, 256)
        or type(plane_group) is not int
        or plane_group < 1
        or source.shape[0] % plane_group
    ):
        raise ValueError(
            "finite [plane,row,C] source and supported bit/group sizes required"
        )
    planes, rows, channels = source.shape
    padded = np.pad(source, ((0, 0), (0, 0), (0, (-channels) % group)))
    grouped = padded.reshape(planes // plane_group, plane_group, rows, -1, group)
    maximum = np.max(np.abs(grouped), axis=(1, 4), keepdims=True)
    limit = (1 << (bits - 1)) - 1
    step = np.where(maximum > 0, maximum / limit, 1.0)
    if not np.isfinite(step).all() or (step <= 0).any():
        raise ValueError("scale outside finite positive FP64 domain")
    codes = np.rint(grouped / step).clip(-limit, limit)
    restored = codes * step
    return {
        "squared_source_error": float(np.square(restored - grouped).sum()),
        "source_energy": float(np.square(grouped).sum()),
        "potential_zero_vectors": int(np.all(codes == 0, axis=-1).sum()),
        "potential_vectors": codes.size // group,
        "logical_scale_values": int(maximum.size),
        "scale_barrier_source_values_per_row_kgroup": plane_group * group,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=ROOT / "reports/statistics/2026-11-24-winograd-operators",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "archive_selective_reference_evidence.py",
            "archive_statistics.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    verify(args.archive)
    attachment = attachment_paths(args.archive)
    rows = []
    for campaign in (
        "winograd-plane-rounding-20261124",
        "winograd-f4-operators-20261124",
    ):
        report_path = args.archive / campaign / "report.json.gz"
        report = json.loads(gzip.decompress(report_path.read_bytes()))
        for index, operator in enumerate(report["operators"]):
            path = attachment[operator["arrays"].removeprefix("results/")]
            assert digest(path) == operator["arrays_sha256"]
            with np.load(path, allow_pickle=False) as data:
                source = data["source"].astype(np.float64)
            if not np.isfinite(source).all():
                raise ValueError("finite source required")
            for group in (128, 256):
                for bits in (4, 6, 8):
                    for plane_group in (1, 4, len(source)):
                        if len(source) % plane_group:
                            continue
                        result = encode(source, bits, group, plane_group)
                        rows.append(
                            dict(
                                campaign=campaign,
                                layer=operator["layer"],
                                operator_index=index,
                                source_sha256=operator["arrays_sha256"],
                                source_shape=list(source.shape),
                                group=group,
                                bits=bits,
                                plane_group=plane_group,
                                **result
                            )
                        )
    summary = []
    for campaign in sorted({r["campaign"] for r in rows}):
        for group in (128, 256):
            for bits in (4, 6, 8):
                for plane_group in sorted(
                    {r["plane_group"] for r in rows if r["campaign"] == campaign}
                ):
                    selected = [
                        r
                        for r in rows
                        if (r["campaign"], r["group"], r["bits"], r["plane_group"])
                        == (campaign, group, bits, plane_group)
                    ]
                    totals = {
                        key: sum(r[key] for r in selected)
                        for key in (
                            "squared_source_error",
                            "source_energy",
                            "potential_zero_vectors",
                            "potential_vectors",
                            "logical_scale_values",
                        )
                    }
                    summary.append(
                        dict(
                            campaign=campaign,
                            group=group,
                            bits=bits,
                            plane_group=plane_group,
                            relative_source_rms=float(
                                np.sqrt(
                                    totals["squared_source_error"]
                                    / totals["source_energy"]
                                )
                            ),
                            potential_zero_fraction=totals["potential_zero_vectors"]
                            / totals["potential_vectors"],
                            **totals
                        )
                    )
    result = dict(
        status="complete",
        scope=__doc__,
        **provenance,
        archive_index_sha256=digest(args.archive / "index.json"),
        archive_evidence_sha256=digest(args.archive / "evidence.json"),
        rows=rows,
        summary=summary,
        limitations=[
            "Reused fixed native-source samples, no new model or inference",
            "Current linear scale shared across contiguous coordinates; this is a BFP control, not a novelty claim",
            "Unweighted transformed-source RMS is not receiving output error or task quality",
            "Potential all-zero vectors are not executed gating, target cycles, bytes or energy",
            "Shared scale is available only after all corresponding coordinates are buffered or replayed",
            "Weights, inverse sensitivity, physical metadata packing and dense output traffic are not included",
        ]
    )
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(args.output / "report.json", result)
    for item in summary:
        if item["bits"] == 8:
            print(
                item["campaign"],
                item["group"],
                item["plane_group"],
                round(item["potential_zero_fraction"], 5),
                round(item["relative_source_rms"], 5),
            )


if __name__ == "__main__":
    main()
