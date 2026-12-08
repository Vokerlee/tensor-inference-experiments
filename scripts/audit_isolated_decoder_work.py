"""Independent dense-support inverse work and conditional quality frontiers.

Reads current mode/index headers, never imports a quantizer, decoder or product
provider. Work frontiers are offline comparisons with explicit copy/sign prices,
not energy, physical scheduling, confidence intervals or runtime selectors.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def dense_base(call):
    _, channels, h, w = call["input_shape"]
    outputs = call["output_shape"][1]
    if (
        h % 4
        or w % 4
        or outputs % 128
        or any(
            call["work"][key]
            for key in ("zero_coordinate_rows", "zero_weight_coordinate_rows")
        )
    ):
        raise ValueError("four-aligned, complete N128, dense-support scope required")
    m, groups = h * w // 4, (channels + 255) // 256
    return dict(
        issued_vectors=16 * groups * m * (outputs // 128),
        inverse_scalar_additions=(28 * groups - 4) * m * outputs,
        scalar_assignments=(8 * groups + 4) * m * outputs,
    )


def header_work(groups, outputs, layout):
    mul = extra_add = signs = copies = decisions = 0
    for group_index, group in enumerate(groups):
        modes, outliers = np.asarray(group["mode"]), np.asarray(group["outlier"])
        if (
            modes.ndim != 2
            or modes.shape[0] != 4
            or modes.shape != outliers.shape
            or not np.isin(modes, [0, 1, 2]).all()
            or not np.isin(outliers, [0, 1, 2, 3]).all()
        ):
            raise ValueError("matching four-coordinate mode/index headers required")
        if (
            np.bincount(modes.ravel(), minlength=3).tolist() != group["mode_counts"]
            or np.bincount(outliers.ravel(), minlength=4).tolist()
            != group["outlier_counts"]
        ):
            raise ValueError("mode/index histogram disagrees")
        selected = np.zeros_like(modes) if layout == "early" else modes
        mul += (
            int(np.where(selected == 0, 8, np.where(selected == 1, 3, 5)).sum())
            * outputs
        )
        split = selected == 2
        role_count = np.where(np.isin(outliers, [1, 2]), 2, 1)
        if layout == "spatial":
            extra_add += int((split[1:3] * role_count[1:3]).sum()) * outputs
            signs += int((split & (outliers == 1)).sum()) * outputs
            if group_index == 0:
                signs += (
                    int((split[:2] & np.isin(outliers[:2], [2, 3])).sum()) * outputs
                )
        elif layout == "vertical":
            signs += int((split & (outliers == 1)).sum()) * outputs
            copies += int(split.sum()) * outputs
        elif layout != "early":
            raise ValueError("declared retirement layout required")
        decisions += modes.size
    return dict(
        scalar_scale_multiplies=mul,
        extra_additions=extra_add,
        leading_scalar_negations=signs,
        extra_assignments=copies,
        current_decision_groups=decisions,
    )


def validate(report, path):
    if report["status"] != "complete":
        raise ValueError("complete decoder report required")
    isolated = {c["case"]: c for c in report["cases"] if "retirement_layout" in c}
    accumulators = {}
    if isolated:
        header_path = path.parent / report["headers"]
        if digest(header_path) != report["headers_sha256"]:
            raise ValueError("current source header container changed")
        seen = set()
        with gzip.open(header_path, "rt") as stream:
            for line in stream:
                header = json.loads(line)
                if header["case"] not in isolated:
                    continue
                key = (header["case"], header["layer"])
                visit = (*key, header["batch_start"])
                if visit in seen:
                    raise ValueError("duplicate region batch")
                seen.add(visit)
                case = isolated[header["case"]]
                call = next(c for c in case["calls"] if c["layer"] == header["layer"])
                _, channels, h, w = call["input_shape"]
                positions = [[y, x] for y in range(0, h, 4) for x in range(0, w, 4)]
                start = header["batch_start"]
                batch = report["settings"]["regions_per_batch"]
                if (
                    type(start) is not int
                    or not 0 <= start < len(positions)
                    or start % batch
                    or header["locations_yx"] != positions[start : start + batch]
                ):
                    raise ValueError("region batch geometry differs")
                if [g["channel_start"] for g in header["groups"]] != list(
                    range(0, channels, 256)
                ):
                    raise ValueError("K-group coverage differs")
                for g in header["groups"]:
                    expected_shape = [
                        16,
                        4 * len(header["locations_yx"]),
                        min(256, channels - g["channel_start"]),
                    ]
                    if g["source_identity"]["shape"] != expected_shape or np.asarray(
                        g["mode"]
                    ).shape != (4, expected_shape[1]):
                        raise ValueError("current source/mode geometry differs")
                work = header_work(
                    header["groups"], call["output_shape"][1], case["retirement_layout"]
                )
                target = accumulators.setdefault(key, {})
                for field, value in work.items():
                    target[field] = target.get(field, 0) + value
        for label, case in isolated.items():
            for call in case["calls"]:
                h, w = call["input_shape"][-2:]
                expected = {
                    (label, call["layer"], i)
                    for i in range(
                        0, (h // 4) * (w // 4), report["settings"]["regions_per_batch"]
                    )
                }
                actual = {v for v in seen if v[:2] == (label, call["layer"])}
                if actual != expected:
                    raise ValueError("complete region-batch coverage required")
    points = []
    for case in report["cases"]:
        total = dict(
            scalar_scale_multiplies=0,
            inverse_scalar_additions=0,
            scalar_assignments=0,
            leading_scalar_negations=0,
            issued_vectors=0,
        )
        for call in case["calls"]:
            base, work = dense_base(call), call["work"]
            if (
                work["issued_vectors"] != base["issued_vectors"]
                or work["scale_exception_fallbacks"]
            ):
                raise ValueError("issued vector or normal-scale scope differs")
            if "retirement_layout" in case:
                current = accumulators[case["case"], call["layer"]]
                expected = dict(
                    scalar_scale_multiplies=current["scalar_scale_multiplies"],
                    inverse_scalar_additions=base["inverse_scalar_additions"]
                    + current["extra_additions"],
                    scalar_assignments=base["scalar_assignments"]
                    + current["extra_assignments"],
                    leading_scalar_negations=current["leading_scalar_negations"],
                    current_decision_groups=current["current_decision_groups"],
                )
                if any(work[k] != value for k, value in expected.items()):
                    raise ValueError(
                        "independent isolated header/work equation disagrees"
                    )
                if work["scalar_zero_synthesis"]:
                    raise ValueError(
                        "dense support cannot synthesize zero output roles"
                    )
                actual = work
            else:
                if (
                    work["modeled_eager_inverse_additions"]
                    != base["inverse_scalar_additions"]
                ):
                    raise ValueError("legacy inverse count disagrees")
                actual = dict(
                    base,
                    scalar_scale_multiplies=work["modeled_source_scale_multiplies"]
                    + work["modeled_weight_or_retirement_multiplies"],
                    leading_scalar_negations=0,
                )
            for field in total:
                total[field] += actual[field]
        points.append(
            dict(
                case=case["case"],
                source=str(path.resolve().relative_to(ROOT)),
                work=total,
                image_mse=case["vs_native"]["image_mse"],
                raw_relative_l2=case["vs_native"]["raw_relative_l2"],
                image_psnr_db=case["vs_native"]["image_psnr_db"],
                main_planes=7 if case.get("retirement_layout") == "vertical" else 6,
            )
        )
    return points


def frontier(points, *, metric, copy_cost, sign_cost):
    costs = [
        p["work"]["scalar_scale_multiplies"]
        + p["work"]["inverse_scalar_additions"]
        + copy_cost * p["work"]["scalar_assignments"]
        + sign_cost * p["work"]["leading_scalar_negations"]
        for p in points
    ]
    return [
        dict(
            case=p["case"],
            source=p["source"],
            weighted_actions=costs[i],
            error=p[metric],
            dominated_by=[
                dict(case=q["case"], source=q["source"])
                for j, q in enumerate(points)
                if costs[j] <= costs[i]
                and q[metric] <= p[metric]
                and (costs[j] < costs[i] or q[metric] < p[metric])
            ],
        )
        for i, p in enumerate(points)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    by_axis, references = {}, {}
    for path in args.reports:
        report = load(path)
        identity = (
            report["input_identity"],
            report["selected_layers"],
            report["native_repeats"],
        )
        axis = report["axis"]
        if axis in references and identity != references[axis]:
            raise ValueError("matched input/scope/native references required")
        references[axis] = identity
        by_axis.setdefault(axis, []).extend(validate(report, path))
    variants = {
        axis: {
            f"{metric}/copy{copy}/sign{sign}": frontier(
                points, metric=metric, copy_cost=copy, sign_cost=sign
            )
            for metric in ("image_mse", "raw_relative_l2")
            for copy in (0, 1)
            for sign in (0, 1)
        }
        for axis, points in by_axis.items()
    }
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            points=by_axis,
            conditional_frontiers=variants,
            limitations=[
                "Independent mode/index work equations only; outputs are not reconstructed from fingerprints.",
                "Copy/sign prices0/1 are explicit alternative action proxies, not target energy, scheduled cycles or a calibration-free quality guarantee.",
                "Dense support and finite-scale scope is checked; this auditor deliberately rejects other support/exception cases.",
                "Current observer, source retention/encoding, metadata, banking, traffic and extra seventh plane remain paid outside the action proxy.",
                "Pareto dominance on one crop is descriptive, not statistically established superiority or a runtime selector.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
