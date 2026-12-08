"""Audited packed-state placement bytes and complete current-input identities.

State interfaces are a selected scope, not whole-chip traffic or energy.
All three real Karatsuba products still pay separate fixed FP32 returns.
"""

import argparse
import hashlib
import json
from pathlib import Path

from array_evidence_audit import digest
from audit_bf16_control_headers import audit as audit_quadratic
from audit_coherent46_headers import audit as audit_complex
from experiment_evidence import save_report, source_provenance
from profile_coordinate_state_cost import placement_bytes
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    with lines(path) as stream:
        return json.load(stream)


def case_inventory(case):
    format = case["coordinate_state_format"]
    if format not in ("fp32", "fp16", "bf16"):
        raise ValueError("explicit typed state required")
    work = [call["work"] for call in case["calls"]]
    totals = {
        name: sum(row[name] for row in work)
        for name in (
            "coordinate_state_read_bytes",
            "coordinate_state_write_bytes",
            "coordinate_state_initialization_bytes",
            "coordinate_state_to_fp32_values",
            "coordinate_fp32_to_state_values",
            "fixed_fp32_return_bytes",
            "scalar_scale_multiplies",
            "issued_vectors",
        )
    }
    updates = totals["coordinate_state_write_bytes"] // (4 if format == "fp32" else 2)
    return dict(
        case=case["case"],
        format=format,
        quality=case["vs_native"],
        tails=case["tails"],
        maximum_owned_internal_workspace_bytes=max(
            row["peak_internal_result_workspace_bytes"] for row in work
        ),
        scalar_state_additions=updates,
        **totals,
        **placement_bytes(
            totals["coordinate_state_read_bytes"],
            totals["coordinate_state_write_bytes"],
            updates,
            totals["fixed_fp32_return_bytes"],
            narrow=format != "fp32",
            initialization=totals["coordinate_state_initialization_bytes"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--historical", nargs="*", type=Path, default=[])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_coherent46_headers.py",
            "audit_bf16_control_headers.py",
            "profile_coordinate_state_cost.py",
            "statistical_jsonl.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    audit_complex(args.source)
    audit_quadratic(args.source)
    report, frozen = load(args.source), load(args.frozen)
    if frozen["status"] != "complete" or len(frozen["operators"]) != 48:
        raise ValueError("complete48-operator screen required")
    if digest(args.frozen.parent / frozen["headers"]) != frozen["headers_sha256"]:
        raise ValueError("frozen headers changed")
    cases = {case["case"]: case for case in report["cases"]}
    hashes = {label: hashlib.sha256() for label in cases}
    with lines(args.source.parent / report["headers"]) as stream:
        for line in stream:
            record = json.loads(line)
            label = record.pop("case")
            hashes[label].update(
                json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
            )
    baseline = cases["coherent46-both-sum"]
    identities = {}
    for label, case in cases.items():
        identities[label] = dict(
            final_words_exact=case["output_identity"] == baseline["output_identity"],
            all_layer_inputs_outputs_exact=[
                (call["layer"], call["input_identity"], call["output_identity"])
                for call in case["calls"]
            ]
            == [
                (call["layer"], call["input_identity"], call["output_identity"])
                for call in baseline["calls"]
            ],
            complete_current_headers_exact=hashes[label].hexdigest()
            == hashes[baseline["case"]].hexdigest(),
            current_header_canonical_hash=hashes[label].hexdigest(),
        )
    historical = []
    for path in args.historical:
        old = load(path)
        if old["status"] != "complete":
            raise ValueError("complete historical controls required")
        matched = []
        for before in old["cases"]:
            if before["case"] not in cases:
                continue
            after = cases[before["case"]]
            for key in ("output_identity", "vs_native", "tails", "calls"):
                if after[key] != before[key]:
                    raise ValueError(
                        "historical control differs: " + before["case"] + "/" + key
                    )
            matched.append(before["case"])
        if not matched:
            raise ValueError("historical report has no matching control")
        historical.append(dict(sha256=digest(path), exact_cases=matched))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            parent_sha256=digest(args.source),
            frozen_sha256=digest(args.frozen),
            cases=[
                case_inventory(case)
                for case in report["cases"]
                if "coordinate_state_format" in case
            ],
            identities_to_materialized_complex=identities,
            historical_controls=historical,
            frozen_aggregate_sse={
                label: sum(
                    operator["cases"][label]["metrics"]["sum_squared_error"]
                    for operator in frozen["operators"]
                )
                for label in frozen["operators"][0]["cases"]
            },
            limitations=[
                "Selected coordinate/raw interface bytes include initial state writes, but exclude inverse/spatial/ARG/metadata accesses, physical line packing, converter service and energy coefficients.",
                "Scalar scales, state adds and conversions still require service; fewer bytes or global MAC ratios alone do not prove throughput or energy savings.",
                "Named owned coordinate/update/inverse arrays exclude caller/source/weight/native-product arenas. No bank schedule, physical SRAM allocation or whole-process memory result.",
                "Each full policy uses its own current propagated inputs. Different FP32 inverse associations can change layer boundaries; one crop is not population/task acceptance.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
