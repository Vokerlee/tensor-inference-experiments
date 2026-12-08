"""Independent complete-decoder conservation for equal-row reconstruction.

Headers prove dispatch/cost coverage, not equality of hidden code values.
Native INT64/unit tests establish the predicate; current canonical row hashes,
trajectories and final words establish the numerical comparison on this input.
"""

import argparse
import hashlib
import json
from pathlib import Path

from array_evidence_audit import digest
from audit_coherent46_headers import audit
from experiment_evidence import save_report, source_provenance
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
BASE = "coherent46-rowwise-fp16"
EQUAL = "coherent46-equal-fp16"
MINUS = "coherent46-minus-fp16"
CHANGED = {
    "issued_vectors",
    "software_integer_matmul_calls",
    "valid_macs",
    "valid_lhs_bytes",
    "weight_contexts",
    "programmed_weight_payload_bytes",
    "integer_recombine_scalar_additions",
    "padded_argument_bytes",
    "fixed_return_vectors",
    "fixed_fp32_return_bytes",
    "padded_product_slots",
}
ADDITIONAL = {
    "equality_scalar_comparisons",
    "equality_reduction_operations",
    "equality_candidate_rows",
    "elided_third_vectors",
    "peak_equality_flag_bytes",
    "peak_equality_comparison_temporary_bytes",
}


def load(path):
    with lines(path) as stream:
        report = json.load(stream)
    if report["status"] != "complete":
        raise ValueError("complete campaign required")
    return report


def normalized_headers(path, label):
    report = load(path)
    state = hashlib.sha256()
    count = 0
    with lines(path.parent / report["headers"]) as stream:
        for line in stream:
            record = json.loads(line)
            if record["case"] != label:
                continue
            record.pop("case")
            for group in record["groups"]:
                for orbit in group["orbits"]:
                    orbit.pop("reconstructed_rows", None)
                for panel in group["panels"]:
                    for source, received in zip(
                        group["orbits"], panel["orbits"], strict=True
                    ):
                        received["issued_vectors_by_piece"] = [
                            sum(bool(value) and bool(active) for value in support)
                            for support, active in zip(
                                source["code_support"],
                                received["weight_support"],
                                strict=True,
                            )
                        ]
            state.update(
                json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
            )
            count += 1
    if not count:
        raise ValueError("nonempty complete source header coverage required")
    return dict(records=count, sha256=state.hexdigest())


def compare_calls(before, after, *, reconstructed):
    if len(before) != len(after):
        raise ValueError("complete matching layer coverage required")
    for a, b in zip(before, after, strict=True):
        for key in (
            "layer",
            "input_shape",
            "output_shape",
            "input_identity",
            "output_identity",
        ):
            if a[key] != b[key]:
                raise ValueError("current layer trajectory changed")
        if reconstructed:
            if set(b["work"]) - set(a["work"]) != ADDITIONAL:
                raise ValueError("explicit reconstruction-only work fields required")
            unchanged_a = {k: v for k, v in a["work"].items() if k not in CHANGED}
            unchanged_b = {
                k: v for k, v in b["work"].items() if k not in CHANGED | ADDITIONAL
            }
            if unchanged_a != unchanged_b:
                raise ValueError(
                    "source, scaling, state, inverse or policy work changed"
                )
            if (
                a["work"]["issued_vectors"]
                != b["work"]["issued_vectors"] + b["work"]["elided_third_vectors"]
            ):
                raise ValueError("array return conservation changed")
        elif a["work"] != b["work"]:
            raise ValueError("fresh historical baseline work changed")


def check(current_path, minus_path, historical_path):
    current, minus, history = map(load, (current_path, minus_path, historical_path))
    for report in (minus, history):
        for key in (
            "reference_sha256",
            "scope_sha256",
            "input_identity",
            "selected_layers",
            "native_repeats",
            "axis",
        ):
            if report[key] != current[key]:
                raise ValueError("matched input/reference/scope required")

    def case(report, label):
        return next(c for c in report["cases"] if c["case"] == label)

    a, b, old, m = (
        case(current, BASE),
        case(current, EQUAL),
        case(history, BASE),
        case(minus, MINUS),
    )
    for key in ("output_identity", "vs_native", "tails", "canonical_source_rows"):
        if a[key] != b[key] or a[key] != old[key]:
            raise ValueError(
                "canonical codes, metrics or complete output words changed"
            )
    compare_calls(old["calls"], a["calls"], reconstructed=False)
    compare_calls(a["calls"], b["calls"], reconstructed=True)
    fingerprints = [
        normalized_headers(path, label)
        for path, label in (
            (current_path, BASE),
            (current_path, EQUAL),
            (historical_path, BASE),
        )
    ]
    if fingerprints[0] != fingerprints[1] or fingerprints[0] != fingerprints[2]:
        raise ValueError(
            "original prepared/source encodings or normalized dispatch changed"
        )
    audited = audit(current_path)
    audited_minus = audit(minus_path)
    rows = []
    for c, checked in ((a, audited), (b, audited), (m, audited_minus)):
        label = c["case"]
        layers = []
        for call in c["calls"]:
            w = call["work"]
            layers.append(
                dict(
                    layer=call["layer"],
                    array_vectors=w["issued_vectors"],
                    elided_third_vectors=w.get("elided_third_vectors", 0),
                    native_context_requests=w["weight_contexts"],
                    native_useful_context_bytes=w["programmed_weight_payload_bytes"],
                    equality_comparisons=w.get("equality_scalar_comparisons", 0),
                    equality_reductions=w.get("equality_reduction_operations", 0),
                )
            )
        rows.append(
            dict(
                case=label,
                quality_vs_native=c["vs_native"],
                independent_totals=checked["cases"][label]["totals"],
                layers=layers,
            )
        )
    return dict(
        cases=rows,
        original_headers_exact_after_dispatch_normalization=fingerprints[0],
        current_words_paths_canonical_codes_and_other_work_exact=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("current", "minus", "historical", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_coherent46_headers.py",
            "audit_joint_column_storage.py",
            "audit_typed_convolution_storage.py",
            "convolution_residency.py",
            "operand_replacement.py",
            "statistical_jsonl.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    result = check(args.current, args.minus, args.historical)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            **result,
            inputs=[
                dict(path=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
                for p in (args.current, args.minus, args.historical)
            ],
            limitations=[
                "One128px current decoder crop/24 layers, not population quality, physical time or energy.",
                "Header reconstruction flags have complete support/cost checks; code equality itself is tested in the native primitive and identified by the recorded source.",
                "Native context requests are observed, not an independently projected physical PE/ARG schedule. Detection, flag storage and return-prefix lifetime still require finite hardware integration.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
