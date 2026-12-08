"""Bound support-proven zero state updates without crediting a gated receiver."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from array_evidence_audit import digest
from audit_coherent46_headers import audit
from coherent_zero_components import known_zero
from experiment_evidence import save_report, source_provenance
from profile_coherent_service import program
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "coherent_zero_components.py",
            "profile_coherent_service.py",
            "coherent_update_service.py",
            "audit_coherent46_headers.py",
            "audit_bf16_control_headers.py",
            "statistical_jsonl.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    audit(args.source)
    with lines(args.source) as stream:
        report = json.load(stream)
    cases = {
        case["case"]: case
        for case in report["cases"]
        if case.get("coordinate_inverse_layout") == "packed-column"
    }
    calls = {
        label: {call["layer"]: call for call in case["calls"]}
        for label, case in cases.items()
    }
    totals = {
        label: {layer: Counter() for layer in layers} for label, layers in calls.items()
    }
    hashes = {label: hashlib.sha256() for label in cases}
    with lines(args.source.parent / report["headers"]) as stream:
        for line in stream:
            record = json.loads(line)
            label = record["case"]
            if label not in cases:
                continue
            layer = record["layer"]
            for panel in range(0, calls[label][layer]["output_shape"][1], 128):
                n = min(128, calls[label][layer]["output_shape"][1] - panel)
                proof = []
                for group in program(record, panel):
                    current = []
                    for support in group:
                        zeros = known_zero(support)
                        row = totals[label][layer]
                        row["scalar_updates"] += len(zeros) * len(zeros[0]) * n
                        row["proven_zero_updates"] += (
                            sum(sum(flags) for flags in zeros) * n
                        )
                        current.append(zeros)
                    proof.append(current)
                hashes[label].update(
                    json.dumps(
                        (layer, record["batch_start"], panel, proof),
                        separators=(",", ":"),
                    ).encode()
                )
    result = []
    for label, layers in totals.items():
        width = 4 if cases[label]["coordinate_state_format"] == "fp32" else 2
        for layer, row in layers.items():
            if (
                row["scalar_updates"]
                != calls[label][layer]["work"]["coordinate_state_write_bytes"] // width
            ):
                raise ValueError(
                    "complete update coverage differs from audited native work"
                )
        summary = sum(layers.values(), Counter())
        summary["potential_scale_multiplies_avoided"] = (
            2 * summary["proven_zero_updates"]
        )
        summary["potential_state_read_write_bytes_avoided"] = (
            2 * width * summary["proven_zero_updates"]
        )
        result.append(
            dict(
                case=label,
                layers=layers,
                totals=summary,
                proven_zero_update_fraction=summary["proven_zero_updates"]
                / summary["scalar_updates"],
                current_zero_proof_hash=hashes[label].hexdigest(),
            )
        )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            parent_sha256=digest(args.source),
            headers_sha256=report["headers_sha256"],
            cases=result,
            limitations=[
                "Sufficient support-only proof; unobserved cancellation zeros are not counted. No new matrix product or observer is used.",
                "This is an opportunity bound, not an implemented gate or a deduction from recorded work. Current baselines continue paying every state update and initialization.",
                "Skipping an additive zero can change signed-zero words in FP16/FP32. Exact replay, lazy initialization, metadata/ports and full propagation need separate validation before crediting savings.",
                "Equal proof hashes across current numerical controls do not establish input-independent structural zeros. Static shape/producer analysis and existing zero-gating hardware are mandatory comparisons.",
                "Avoided scales/read-write bytes are a maximum within this sufficient set and stated payload scope, not whole-energy savings. Inverse conversions, queues, prefix work and other operators remain additional.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
