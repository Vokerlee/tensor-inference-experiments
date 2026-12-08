"""Independent coverage, INT8 issue, observer and complex-state accounting.

No transform, quantizer, decoder or product implementation is imported. The
recorded support is evidence about issued rows, not proof of numerical codes.
All three real products of each non-real orbit pay separate fixed returns.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
# Independently enumerate the conjugacy classes of 0, 1, -1, i, -i, infinity.
CONJUGATE = (0, 1, 2, 4, 3, 5)
ORBITS = tuple(
    (i, j, 1 if (i, j) == (CONJUGATE[i], CONJUGATE[j]) else 3)
    for i in range(6)
    for j in range(6)
    if (i, j) <= (CONJUGATE[i], CONJUGATE[j])
)
GUARDS = ("fixed-half", "sum-aware")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(path):
    with lines(path) as stream:
        report = json.load(stream)
    require(report["status"] == "complete", "complete campaign required")
    headers = path.parent / report["headers"]
    require(digest(headers) == report["headers_sha256"], "header hash changed")
    cases = {case["case"]: case for case in report["cases"]}
    require(len(cases) == len(report["cases"]), "unique cases required")
    chosen = {key: case for key, case in cases.items() if "coherent46_guards" in case}
    require(bool(chosen), "coherent comparison required")
    batch = report["settings"]["regions_per_batch"]
    require(type(batch) is int and 1 <= batch <= 16, "bounded cohort required")
    expected, seen, totals, calls = set(), set(), {}, {}
    for label, case in chosen.items():
        require(case["status"] == "complete", "complete cases required")
        guards = case["coherent46_guards"]
        require(set(guards) == {"source", "weight"}, "both declared guards required")
        require(all(v in GUARDS for v in guards.values()), "known guards required")
        calls[label] = {call["layer"]: call for call in case["calls"]}
        require(len(calls[label]) == len(case["calls"]), "unique layers required")
        totals[label] = {}
        for layer, call in calls[label].items():
            h, w = call["input_shape"][-2:]
            require(h > 0 and w > 0 and h % 4 == w % 4 == 0, "aligned image required")
            expected.update(
                (label, layer, start) for start in range(0, h * w // 16, batch)
            )
            totals[label][layer] = dict(
                array_vectors=0,
                valid_macs=0,
                valid_lhs_bytes=0,
                weight_payload_bytes=0,
                weight_contexts=0,
            )
    with gzip.open(headers, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            label = record["case"]
            if label not in chosen:
                continue
            layer, start = record["layer"], record["batch_start"]
            visit = label, layer, start
            require(
                visit in expected and visit not in seen,
                "unique complete region required",
            )
            seen.add(visit)
            call = calls[label][layer]
            _, channels, h, w = call["input_shape"]
            outputs = call["output_shape"][1]
            locations = [[y, x] for y in range(0, h, 4) for x in range(0, w, 4)]
            require(
                record["locations_yx"] == locations[start : start + batch],
                "region geometry differs",
            )
            r = len(record["locations_yx"])
            groups = record["groups"]
            require(
                [g["channel_start"] for g in groups] == list(range(0, channels, 256)),
                "complete K256 blocks required",
            )
            for group in groups:
                guards = chosen[label]["coherent46_guards"]
                require(
                    group["source_guard"] == guards["source"]
                    and group["weight_guard"] == guards["weight"],
                    "group guards differ",
                )
                k = min(256, channels - group["channel_start"])
                require(
                    group["source_identity"]["shape"] == [6, 6, r, k],
                    "complex source shape differs",
                )
                require(
                    [o["coordinate"] for o in group["orbits"]]
                    == [[i, j] for i, j, _ in ORBITS],
                    "complete unique source orbits required",
                )
                supports = []
                for orbit, (_, _, pieces) in zip(group["orbits"], ORBITS):
                    require(
                        orbit["codes"]["shape"] == [pieces, r, k]
                        and orbit["steps"]["shape"] == [r],
                        "coherent codes or scale shape differs",
                    )
                    support = np.asarray(orbit["code_support"])
                    require(
                        support.dtype == bool and support.shape == (pieces, r),
                        "typed complete source support required",
                    )
                    supports.append(support)
                require(
                    [p["panel_start"] for p in group["panels"]]
                    == list(range(0, outputs, 128)),
                    "complete N128 panels required",
                )
                for panel in group["panels"]:
                    n = min(128, outputs - panel["panel_start"])
                    require(
                        [o["coordinate"] for o in panel["orbits"]]
                        == [[i, j] for i, j, _ in ORBITS],
                        "complete unique panel orbits required",
                    )
                    for source, orbit, (_, _, pieces) in zip(
                        supports, panel["orbits"], ORBITS
                    ):
                        weight = np.asarray(orbit["weight_support"])
                        require(
                            weight.dtype == bool and weight.shape == (pieces,),
                            "typed weight support required",
                        )
                        counts = (source & weight[:, None]).sum(axis=1)
                        require(
                            counts.tolist() == orbit["issued_vectors_by_piece"],
                            "all real product issues must be paid",
                        )
                        count, contexts = int(counts.sum()), int((counts > 0).sum())
                        total = totals[label][layer]
                        total["array_vectors"] += count
                        total["valid_macs"] += count * k * n
                        total["valid_lhs_bytes"] += count * k
                        total["weight_contexts"] += contexts
                        total["weight_payload_bytes"] += contexts * k * n
    require(seen == expected, "all regions required including zero work")
    for label, layers in totals.items():
        extra = int(chosen[label]["coherent46_guards"]["source"] == "sum-aware")
        for layer, count in layers.items():
            call = calls[label][layer]
            work = call["work"]
            for key, field in (
                ("array_vectors", "issued_vectors"),
                ("array_vectors", "fixed_return_vectors"),
                ("valid_macs", "valid_macs"),
                ("valid_lhs_bytes", "valid_lhs_bytes"),
                ("weight_contexts", "weight_contexts"),
                ("weight_payload_bytes", "programmed_weight_payload_bytes"),
            ):
                require(
                    count[key] == work[field], "independent issue/work totals differ"
                )
            _, c, h, w = call["input_shape"]
            n = call["output_shape"][1]
            r, groups = h * w // 16, (c + 255) // 256
            peak_r, peak_n = min(batch, r), min(128, n)
            sizes = dict(
                peak_complex_coordinate_bytes=36 * peak_r * peak_n * 8,
                peak_complex_spatial_bytes=16 * peak_r * peak_n * 8,
                retained_plane_bytes=52 * peak_r * peak_n * 8,
                peak_inverse_intermediate_bytes=24 * peak_r * peak_n * 8,
                peak_transformed_source_bytes=36 * peak_r * c * 8,
                peak_encoded_source_bytes=46 * peak_r * c + 26 * peak_r * groups * 4,
                prepared_bank_payload_bytes=46 * c * n + 26 * groups * n * 4,
                peak_oracle_raw_dot_bytes=3 * peak_r * peak_n * 4,
            )
            require(
                all(work[k] == v for k, v in sizes.items()),
                "materialized complex state or code/scale payload differs",
            )
            scalar = dict(
                current_range_values=36 * r * c,
                observer_scalar_additions=extra * 10 * r * c,
                observer_scalar_absolute_values=(36 + 10 * extra) * r * c,
                observer_scalar_maximum_comparisons=26 * r * (c - groups)
                + (10 + 10 * extra) * r * c,
                integer_code_sum_additions=10 * r * c,
                source_code_values=46 * r * c,
                source_scale_values=26 * r * groups,
                scalar_divisions=36 * r * c,
                scalar_roundings=36 * r * c,
                scalar_scale_multiplies=104 * r * n * groups,
                integer_recombine_scalar_additions=30 * r * n * groups,
                scalar_complex_accumulations=36 * r * n * groups,
                conjugate_scalar_assignments=20 * r * n * groups,
                conjugate_scalar_negations=10 * r * n * groups,
                policy_matrix_products=0,
                padded_argument_bytes=256 * count["array_vectors"],
                fixed_fp32_return_bytes=512 * count["array_vectors"],
                padded_product_slots=256 * 128 * count["array_vectors"],
            )
            require(
                all(work[k] == v for k, v in scalar.items()),
                "observer, epilogue or fixed interface work differs",
            )
    return dict(
        report_sha256=digest(path),
        headers_sha256=report["headers_sha256"],
        cases={
            label: dict(
                layers=layers,
                totals={
                    key: sum(row[key] for row in layers.values())
                    for key in next(iter(layers.values()))
                },
            )
            for label, layers in totals.items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    result = audit(args.report)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            **result,
            limitations=[
                "Support records check all real issues, not numerical code correctness, which has an independent wide-dot oracle.",
                "Program bytes assume only within-cohort weight reuse; no physical SRAM schedule, optimal context reuse, total energy or chip clocks is established.",
                "The existing full-complex numerical state is charged; a smaller conjugate-packed physical arena is unimplemented.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
