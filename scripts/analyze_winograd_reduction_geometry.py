"""Nominal Winograd reduction-width geometry from retained decoder profiles.

Uses shape-only profiles with no weights/inference. Dense packed channels and
spatial/temporal reduction are assumed; transforms, weights, banks and finite
queues are not priced. Nominal row/panel counts are not target cycles or energy.
"""

import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path

from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def count_tiles(extents, m, transformed, direct_per_point):
    if (
        not extents
        or m < 1
        or min(extents) < 1
        or transformed < 1
        or direct_per_point < 1
    ):
        raise ValueError("positive tile extents and primitive counts required")
    groups = []
    for extent in extents:
        full, tail = divmod(extent, m)
        axis = [(m, full)] if full else []
        if tail:
            axis.append((tail, 1))
        groups.append(axis)
    nominal, best, points = 0, 0, 0
    for block in itertools.product(*groups):
        valid = multiplicity = 1
        for width, copies in block:
            valid *= width
            multiplicity *= copies
        direct = valid * direct_per_point
        nominal += multiplicity * transformed
        best += multiplicity * min(direct, transformed)
        points += multiplicity * valid
    return nominal, best, points


def run(args):
    models = []
    for path in sorted(args.profiles.glob("*-clean.json.gz")):
        raw = gzip.decompress(path.read_bytes())
        profile = json.loads(raw)
        rows = []
        for call in profile["geometry"]["convolution_calls"]:
            if not call["spatial_winograd_shape_candidate"] or call["groups"] != 1:
                continue
            if (
                call["kernel"][-2:] != [3, 3]
                or call["stride"][-2:] != [1, 1]
                or call["dilation"][-2:] != [1, 1]
            ):
                raise ValueError(
                    "candidate profile violates dense stride-one spatial kernel contract"
                )
            shape = call["output_shape"]
            batch, temporal = shape[0], (shape[2] if call["dimensions"] == 3 else 1)
            height, width = shape[-2:]
            channel = call["channels"]
            kt = call["kernel"][0] if call["dimensions"] == 3 else 1
            panels = (call["outputs"] + 127) // 128
            row = dict(
                layer=call["name"],
                channels=channel,
                outputs=call["outputs"],
                kernel=call["kernel"],
                output_shape=shape,
                macs=call["macs"],
                mappings=[],
            )
            for reduction in (128, 256):
                direct_per = (9 * kt * channel + reduction - 1) // reduction
                direct = batch * temporal * height * width * direct_per * panels
                for m in (2, 4):
                    spatial = (m + 2) ** 2 * (
                        (kt * channel + reduction - 1) // reduction
                    )
                    ns, bs, points = count_tiles(
                        (height, width), m, spatial, direct_per
                    )
                    assert points == height * width
                    item = dict(
                        reduction=reduction,
                        tile=m,
                        direct=direct,
                        spatial_nominal=batch * temporal * panels * ns,
                        spatial_with_best_direct_boundary=batch
                        * temporal
                        * panels
                        * bs,
                    )
                    if call["full_3d_winograd_shape_candidate"]:
                        full = (m + 2) ** 3 * ((channel + reduction - 1) // reduction)
                        nf, bf, points = count_tiles(
                            (temporal, height, width), m, full, direct_per
                        )
                        assert points == temporal * height * width
                        item.update(
                            full3d_nominal=batch * panels * nf,
                            full3d_with_best_direct_boundary=batch * panels * bf,
                        )
                    row["mappings"].append(item)
            rows.append(row)
        total = sum(row["macs"] for row in rows)
        if not total:
            raise ValueError("profile has no supported spatial candidates")
        summary = []
        for reduction in (128, 256):
            for m in (2, 4):
                selected = [
                    (
                        r,
                        next(
                            x
                            for x in r["mappings"]
                            if x["reduction"] == reduction and x["tile"] == m
                        ),
                    )
                    for r in rows
                ]
                spatial_bad = sum(
                    r["macs"]
                    for r, x in selected
                    if x["spatial_nominal"] >= x["direct"]
                )
                full = [(r, x) for r, x in selected if "full3d_nominal" in x]
                full_macs = sum(r["macs"] for r, x in full)
                item = dict(
                    reduction=reduction,
                    tile=m,
                    candidate_macs=total,
                    spatial_no_nominal_advantage_macs=spatial_bad,
                    spatial_no_nominal_advantage_fraction=spatial_bad / total,
                    direct_vectors=sum(x["direct"] for r, x in selected),
                    spatial_vectors_with_best_direct_boundary=sum(
                        x["spatial_with_best_direct_boundary"] for r, x in selected
                    ),
                )
                if full:
                    item.update(
                        full3d_eligible_same_operator_spatial_vectors=sum(
                            x["spatial_with_best_direct_boundary"] for r, x in full
                        ),
                        full3d_candidate_macs=full_macs,
                        full3d_not_better_than_spatial_macs=sum(
                            r["macs"]
                            for r, x in full
                            if x["full3d_with_best_direct_boundary"]
                            >= x["spatial_with_best_direct_boundary"]
                        ),
                        full3d_vectors_with_best_direct_boundary=sum(
                            x["full3d_with_best_direct_boundary"] for r, x in full
                        ),
                    )
                    item["full3d_not_better_than_spatial_fraction"] = (
                        item["full3d_not_better_than_spatial_macs"] / full_macs
                    )
                summary.append(item)
        models.append(
            dict(
                model=profile["model"],
                source_profile=path.name,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_payload_sha256=hashlib.sha256(raw).hexdigest(),
                scope=profile["scope"],
                whole_model_matrix_conv_macs=profile["geometry"][
                    "matrix_and_convolution_macs"
                ],
                candidate_mac_fraction=total
                / profile["geometry"]["matrix_and_convolution_macs"],
                rows=rows,
                summary=summary,
            )
        )
    if not models:
        raise ValueError("no pinned profiles found")
    report = {
        "status": "complete",
        "scope": __doc__,
        **source_provenance(
            ROOT,
            (
                "analyze_winograd_reduction_geometry.py",
                "experiment_evidence.py",
                "array_evidence_audit.py",
            ),
        ),
        "assumptions": {
            "output_columns": 128,
            "reduction_widths": [128, 256],
            "dense_groups_only": True,
            "boundaries": "For every full or tail tile, choose min(masked fixed Winograd, direct valid-point count); no transform/setup cost included",
        },
        "models": models,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(args.output / "report.json", report)
    print("Analyzed", len(models), "pinned shape profiles", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles",
        type=Path,
        default=ROOT / "reports/statistics/2026-11-30-decoder-geometry",
    )
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
