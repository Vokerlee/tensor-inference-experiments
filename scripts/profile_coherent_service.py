"""Current-header vector-service demands and bounded coordinate-update witnesses.

No neural network is rerun. Resource units and slots are explicit assumptions;
inverse resource bounds remain separate from the finite update schedule.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from math import ceil
from pathlib import Path

from array_evidence_audit import digest
from audit_bf16_control_headers import audit as audit_quadratic
from audit_coherent46_headers import audit as audit_complex
from coherent_update_service import Contract, simulate
from experiment_evidence import save_report, source_provenance
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]


def demand(case):
    format = case["coordinate_state_format"]
    if format not in ("fp32", "fp16", "bf16"):
        raise ValueError("explicit typed state required")
    work = [call["work"] for call in case["calls"]]

    def total(name):
        return sum(row.get(name, 0) for row in work)

    arithmetic = dict(
        scales=total("scalar_scale_multiplies"),
        state_adds=total("coordinate_state_write_bytes")
        // (4 if format == "fp32" else 2),
        integer_recombine=total("integer_recombine_scalar_additions"),
        inverse_adds=total("packed_inverse_scalar_additions")
        + total("column_inverse_scalar_additions"),
        inverse_copies=total("packed_inverse_scalar_assignments")
        + total("column_inverse_scalar_assignments"),
        inverse_signs=total("packed_inverse_scalar_negations")
        + total("column_inverse_scalar_negations"),
    )
    conversion = total("coordinate_state_to_fp32_values") + total(
        "coordinate_fp32_to_state_values"
    )
    vectors = total("issued_vectors")
    return dict(
        case=case["case"],
        format=format,
        array_vectors=vectors,
        scalar_arithmetic=arithmetic,
        scalar_conversions=conversion,
        ideal_global128_arithmetic_vectors=ceil(sum(arithmetic.values()) / 128),
        ideal_global128_conversion_vectors=ceil(conversion / 128),
        arithmetic_vectors_per_array_interval=sum(arithmetic.values()) / (128 * vectors)
        if vectors
        else None,
        conversion_vectors_per_array_interval=conversion / (128 * vectors)
        if vectors
        else None,
        state_initialization_write_bytes=total("coordinate_state_initialization_bytes"),
        inherited_quality=case["vs_native"],
    )


def program(record, panel):
    result = []
    for group in record["groups"]:
        rhs = next(p for p in group["panels"] if p["panel_start"] == panel)
        current = []
        for source, weight in zip(group["orbits"], rhs["orbits"], strict=True):
            if source["coordinate"] != weight["coordinate"]:
                raise ValueError("matching orbit coordinates required")
            support = source["code_support"]
            layout = source.get("product_layout", "karatsuba")
            if layout == "packed-components":
                if (
                    group.get("product_layout") != "packed-components-v1"
                    or weight.get("product_layout") != layout
                    or len(support) != 3
                    or len(weight["weight_support"]) != 2
                ):
                    raise ValueError(
                        "explicit logical-three/physical-two contract required"
                    )
                shared = tuple(
                    a or b for a, b in zip(support[0], support[1], strict=True)
                )
                support = (shared, shared)
            elif layout != "karatsuba":
                raise ValueError("declared real-product layout required")
            current.append(
                tuple(
                    tuple(value and live for value in support)
                    for support, live in zip(
                        support, weight["weight_support"], strict=True
                    )
                )
            )
        result.append(tuple(current))
    return tuple(result)


def select(path, report, *, label="coherent46-packed-fp16"):
    case = next(c for c in report["cases"] if c["case"] == label)
    calls = {call["layer"]: call for call in case["calls"]}
    chosen = {}
    with lines(path.parent / report["headers"]) as stream:
        for line in stream:
            record = json.loads(line)
            if record["case"] != label:
                continue
            call = calls[record["layer"]]
            for panel in dict.fromkeys((0, (call["output_shape"][1] - 1) // 128 * 128)):
                groups = program(record, panel)
                rows = len(record["locations_yx"])
                issued = sum(
                    sum(piece) for group in groups for orbit in group for piece in orbit
                )
                logical = rows * sum(len(orbit) for group in groups for orbit in group)
                item = dict(
                    case=label,
                    layer=record["layer"],
                    batch_start=record["batch_start"],
                    panel_start=panel,
                    outputs=min(128, call["output_shape"][1] - panel),
                    rows=rows,
                    groups=groups,
                    header_record_sha256=hashlib.sha256(
                        json.dumps(
                            record, sort_keys=True, separators=(",", ":")
                        ).encode()
                    ).hexdigest(),
                    array_vectors=issued,
                    logical_packets=logical,
                )
                if "cohort_plan" in call:
                    item["cohort_plan"] = call["cohort_plan"]
                if (
                    case.get("complex_product_layout")
                    or case.get("complex_karatsuba_sign", 1) != 1
                ):
                    item["service_layout"] = case.get(
                        "complex_product_layout", "karatsuba"
                    )
                    item["karatsuba_sign"] = case.get("complex_karatsuba_sign", 1)
                # Shape/support extrema select witnesses, not deployed policies.
                keys = {
                    "smallest-region": -rows,
                    "largest-region": rows,
                    "most-K-groups": len(groups),
                    "most-zero-fraction": 1 - issued / logical,
                }
                for criterion, key in keys.items():
                    if criterion not in chosen or key > chosen[criterion][0]:
                        chosen[criterion] = key, item
    result = {}
    for criterion, (_, item) in chosen.items():
        key = item["layer"], item["batch_start"], item["panel_start"]
        if key not in result:
            result[key] = dict(**item, selection_criteria=[])
        result[key]["selection_criteria"].append(criterion)
    return list(result.values())


def inverse_bound(rows, format, contract):
    if (
        type(rows) is not int
        or rows < 1
        or format not in ("fp32", "fp16", "bf16")
        or not isinstance(contract, Contract)
    ):
        raise ValueError(
            "positive inverse geometry, typed state and service contract required"
        )
    narrow = format != "fp32"
    arithmetic = 181 * rows  # Executed140adds+40copies+1sign, not a CSE optimum.
    conversions = 36 * rows * narrow
    if contract.conversion_vectors is None:
        arithmetic += conversions
    return dict(
        arithmetic_vector_operations=181 * rows,
        conversion_vector_operations=conversions,
        state_read_vectors=36 * rows,
        resource_minimum_slots=max(
            ceil(arithmetic / contract.arithmetic_vectors),
            ceil(conversions / contract.conversion_vectors)
            if contract.conversion_vectors
            else 0,
            ceil(36 * rows / contract.state_reads),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "coherent_update_service.py",
            "audit_coherent46_headers.py",
            "audit_bf16_control_headers.py",
            "statistical_jsonl.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    audit_complex(args.source)
    audit_quadratic(args.source)
    with lines(args.source) as stream:
        report = json.load(stream)
    samples = select(args.source, report)
    if not samples:
        raise ValueError("complete current packed-FP16 witnesses required")
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="running",
        **provenance,
        parent_sha256=digest(args.source),
        headers_sha256=report["headers_sha256"],
        demands=[
            demand(case)
            for case in report["cases"]
            if "coordinate_state_format" in case
        ],
        witnesses=[],
        limitations=[
            "No model or tensor outputs created. Inherited numerical quality belongs to the existing complete policies, not a new inference at other resource capacities.",
            "One logical packet descriptor per slot, including explicit synthesized zeros. Issued packets alone use the fixed128-FP32 link; zero packets still pay dense coordinate updates and prefix service. This does not model an independently compacting array front end.",
            "Oldest-ready vector stages, unit dependent-stage latency and same-slot prefix/state/tag forwarding on independent1R1W ports are declared assumptions. State read/write locks and K-version tags prevent lost or reordered updates.",
            "Arithmetic capacities count128-lane operations; INT/FP arithmetic shares the declared pool, including conversion in shared mode. Dedicated-converter capacities are different assumptions, not measured hardware capabilities. Tail lanes remain reserved in finite witnesses.",
            "Two raw prefix planes, fixed return queue, per-inflight state registers and descriptor reservations are charged. Actual tag bit widths, pipeline registers, range-admission logic and physical SRAM banks remain unspecified.",
            "Initialization completes before the offered stream. Inverse resource bounds are separate and optimistic: no finite inverse dependency schedule, local register-file ports, spatial stores, source transforms/quantization/statistics, weight setup, energy or chip clocks are established.",
            "Global arithmetic/conversion bounds permit ideal cross-packet lane packing and perfect overlap. They describe the executed graph including copies/signs, not an optimal algorithm or a dedicated-transform implementation.",
        ],
    )
    for sample in samples:
        runs = []
        for rate in (1, 2, 4, 8):
            for conversion in (None, 1):
                for queue in (1, 8, 32):
                    contract = Contract(
                        arithmetic_vectors=rate,
                        conversion_vectors=conversion,
                        queue_packets=queue,
                    )
                    run = simulate(
                        sample["groups"], sample["outputs"], "fp16", contract
                    )
                    r, g, n = sample["rows"], len(sample["groups"]), sample["outputs"]
                    if not (
                        run["array_vectors"] == sample["array_vectors"]
                        and run["logical_packet_opportunities"]
                        == sample["logical_packets"]
                        and run["update_arithmetic_vector_operations"] == 138 * r * g
                        and run["update_conversion_vector_operations"] == 72 * r * g
                        and run["state_update_read_bytes"]
                        == run["state_update_write_bytes"]
                        == 72 * r * g * n
                    ):
                        raise ValueError(
                            "closed-form header work disagrees with finite schedule"
                        )
                    runs.append(
                        dict(
                            contract=asdict(contract),
                            schedule=run,
                            inverse_resource_bound=inverse_bound(r, "fp16", contract),
                        )
                    )
        result["witnesses"].append(dict(sample=sample, runs=runs))
        save_report(args.output / "report.json", result)
        print(
            "COHERENT_SERVICE_WITNESS",
            sample["layer"],
            sample["rows"],
            len(sample["groups"]),
            flush=True,
        )
    result["status"] = "complete"
    save_report(args.output / "report.json", result)


if __name__ == "__main__":
    main()
