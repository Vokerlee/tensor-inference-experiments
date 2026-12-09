"""Profile contiguous V groups from preserved attention captures.

Accepts the existing P/V capture report, including its archived gzip form.
Only V arrays are read; this does not replay a policy or infer QK precision.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from attention_receiver_geometry import block_geometry, summarize
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--capture-root", type=Path, default=ROOT)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--key-tile", type=int, default=256)
    parser.add_argument("--groups", type=int, nargs="+", default=(1, 2, 4, 8))
    args = parser.parse_args()
    if args.key_tile <= 0 or any(g <= 0 or args.key_tile % g for g in args.groups):
        parser.error("every group count must divide the positive key tile")
    if args.output.exists():
        raise FileExistsError(args.output)
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "attention_receiver_geometry.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    reader = gzip.open if args.parent.suffix == ".gz" else open
    with reader(args.parent, "rt") as stream:
        parent = json.load(stream)
    if parent["status"] != "complete":
        raise ValueError("a complete P/V capture is required")
    records, sources = [], []
    capture_root = args.capture_root.resolve()
    for run in parent["runs"]:
        source = (capture_root / run["arrays"]).resolve()
        source.relative_to(capture_root)
        source_hash = digest(source)
        if source_hash != run["arrays_sha256"]:
            raise ValueError("capture digest changed")
        sources.append(dict(path=run["arrays"], sha256=source_hash, image_size=run["image_size"]))
        with np.load(source, allow_pickle=False) as archive:
            for key in sorted(k for k in archive.files if k.endswith("-v")):
                value = np.asarray(archive[key], dtype=np.float64)
                if value.ndim != 2 or not np.isfinite(value).all():
                    raise ValueError("capture V must be a finite key-by-channel matrix")
                length, channels = value.shape
                for start in range(0, length - args.key_tile + 1, args.key_tile):
                    block = value[start : start + args.key_tile]
                    for groups in args.groups:
                        records.append(
                            dict(
                                image_size=run["image_size"],
                                capture=key,
                                start=start,
                                keys=args.key_tile,
                                groups=groups,
                                group_keys=args.key_tile // groups,
                                active_output_channels=channels,
                                physical_output_channels=128,
                                physical_output_panels=(channels + 127) // 128,
                                output_padding=(-channels) % 128,
                                logical_tail_keys_not_profiled=length % args.key_tile,
                                **block_geometry(block, groups),
                            )
                        )
    summaries = []
    for size in sorted({r["image_size"] for r in records}):
        for groups in args.groups:
            selected = [r for r in records if r["image_size"] == size and r["groups"] == groups]
            summaries.append(
                dict(
                    image_size=size,
                    groups=groups,
                    blocks=len(selected),
                    max_radius_ratio=summarize([r["maximum_radius_over_diameter"] for r in selected]),
                    mean_radius_ratio=summarize([r["mean_radius_over_diameter"] for r in selected]),
                    removed_squared_norm_fraction=summarize([r["removed_squared_norm_fraction"] for r in selected]),
                    max_radius_at_most_quarter=sum(r["maximum_radius_over_diameter"] <= 0.25 for r in selected),
                    max_radius_at_most_eighth=sum(r["maximum_radius_over_diameter"] <= 0.125 for r in selected),
                )
            )
    if not records:
        raise ValueError("no complete key tile was present")
    report = dict(
        status="complete",
        scope=__doc__,
        **provenance,
        parent_report_sha256=digest(args.parent),
        checkpoint=parent.get("checkpoint"),
        sources=sources,
        records=records,
        summaries=summaries,
        limits=[
            "Existing sampled activations, not new model inference or a precision-policy substitution.",
            "Receiver geometry alone does not determine output error or a useful admission rate.",
            "L-infinity boxes differ from squared-norm removal by group means.",
            "Only complete key tiles are profiled; remaining keys are explicitly counted.",
            "Output padding is a shape observation, not a cycle or energy measurement.",
        ],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_report(args.output, report)
    print(json.dumps(dict(output=str(args.output), records=len(records))))


if __name__ == "__main__":
    main()
