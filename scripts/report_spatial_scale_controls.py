"""Compare audited source/weight scale choices without mixing their work masks.

Pool squared errors/energies explicitly; do not average layer relative errors.
Only no-offset execution is compared. Dense post-transform F2 counts are a
shape control, before optional zero skipping, not a measured energy denominator.
"""

import argparse
import csv
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def pooled(rows):
    error = sum(row["sum_squared_error"] for row in rows)
    energy = sum(row["reference_squared_energy"] for row in rows)
    return dict(
        sum_squared_error=error,
        reference_squared_energy=energy,
        relative_l2=float(np.sqrt(error / energy)) if energy else None,
    )


def work_fields(operator, original_work=None):
    rows = [row for row in operator["execution"] if row["source_mode"] == "none"]
    assert rows
    result = {
        name: sum(row[name] for row in rows)
        for name in ["direct_vectors", "issued_vectors", "saved_vectors"]
    }
    if all("prepared_weight_digit_bank_bytes" in row for row in rows):
        result["prepared_digit_bank_bytes"] = sum(
            row["prepared_weight_digit_bank_bytes"] for row in rows
        )
    else:
        assert original_work is not None
        prepared = 0
        for row in rows:
            old = next(
                r
                for r in original_work["rows"]
                if r["group"] == row["group"]
                and r["factored_endpoints"]
                and r["source_mode"] == "none"
                and r["weight_mode"] == "none"
            )
            assert (
                row["source_code_identity"] == old["source_code_identity"]
                and row["weight_code_identity"] == old["weight_code_identity"]
            )
            prepared += old["all_prepared_nonzero_weight_digit_bank_payload_bytes"]
        result["prepared_digit_bank_bytes"] = prepared
    result["clamped_groups"] = sum(
        r.get("source_minimum_step_clamped_groups", 0)
        + r.get("weight_minimum_step_clamped_groups", 0)
        for r in rows
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audits", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        sources=[],
        inputs=[],
        operators=[],
        limitations=[
            "Audited frozen samples and no-offset work only; not full-network quality, target timing or energy",
            "Pooled operator relativeL2 is not a task metric and does not replace per-operator results",
            "Prepared weight bytes are aggregate bank payloads, not compulsory transfers or simultaneous residency",
            "Post-transform F2 dense counts omit optional zero skipping and have a different quantizer",
        ]
    )
    signatures = None
    seen = set()
    for path in args.audits:
        audit = json.loads(path.read_text())
        assert audit["status"] == "complete"
        source_path = ROOT / audit["source_report"]
        assert digest(source_path) == audit["source_report_sha256"]
        producer = json.loads(source_path.read_text())
        assert producer["status"] == "complete"
        contract = producer.get("quantization_contract", {})
        label = (
            contract.get("source_encoding", "pot")
            + "-"
            + contract.get("weight_encoding", "pot")
        )
        assert label not in seen
        seen.add(label)
        current = {
            (
                o["capture"],
                o["layer"],
                o["source_arrays_sha256"],
                o["weight_fp32_sha256"],
                o["bias_fp32_sha256"],
                tuple(o["output_shape"]),
            )
            for o in producer["operators"]
        }
        assert len(current) == len(producer["operators"]), "duplicate operator records"
        if signatures is None:
            signatures = current
        assert signatures == current, "scale choices use different captured operators"
        assert {(o["capture"], o["layer"]) for o in producer["operators"]} == {
            (o["capture"], o["layer"]) for o in audit["operators"]
        }
        old_path = ROOT / producer["source_report"]
        assert digest(old_path) == producer["source_report_sha256"]
        old = json.loads(old_path.read_text())
        report["sources"].append(
            dict(
                encoding=label,
                producer_report=str(source_path.relative_to(ROOT)),
                producer_sha256=digest(source_path),
                audit_report=str(path.resolve().relative_to(ROOT)),
                audit_sha256=digest(path),
            )
        )
        for capture in sorted({o["capture"] for o in producer["operators"]}):
            selected = [o for o in producer["operators"] if o["capture"] == capture]
            quality = []
            baseline = []
            counts = []
            wins = 0
            different = 0
            max_difference = 0
            dense = 0
            for operator in selected:
                metrics = {m["case"]: m for m in operator["metrics"]}
                main = metrics["group_retired_fp32"]
                fixed = metrics["f2-linear-output"]
                original = next(
                    o
                    for o in old["operators"]
                    if o["capture"] == capture and o["layer"] == operator["layer"]
                )
                work = work_fields(operator, original)
                regions, channels = operator["source_shape"][:2]
                outputs = operator["output_shape"][1]
                fixed_vectors = (
                    16
                    * 4
                    * regions
                    * ((channels + 255) // 256)
                    * ((outputs + 127) // 128)
                )
                win = main["sum_squared_error"] <= fixed["sum_squared_error"]
                wins += win
                report["operators"].append(
                    dict(
                        encoding=label,
                        capture=capture,
                        layer=operator["layer"],
                        **work,
                        relative_l2=main["relative_l2"],
                        post_f2_linear_relative_l2=fixed["relative_l2"],
                        wins_vs_post_f2_linear=bool(win),
                        post_f2_linear_dense_vectors=fixed_vectors
                    )
                )
                quality.append(main)
                baseline.append(fixed)
                counts.append(work)
                dense += fixed_vectors
                different += operator["integer_vs_partial_fp32"]["different_values"]
                max_difference = max(
                    max_difference,
                    operator["integer_vs_partial_fp32"]["maximum_absolute_difference"],
                )
            totals = {key: sum(c[key] for c in counts) for key in counts[0]}
            report["inputs"].append(
                dict(
                    encoding=label,
                    capture=capture,
                    operators=len(selected),
                    **pooled(quality),
                    **totals,
                    saved_vectors_percent=(
                        100 * totals["saved_vectors"] / totals["direct_vectors"]
                        if totals["direct_vectors"]
                        else None
                    ),
                    post_f2_linear_relative_l2=pooled(baseline)["relative_l2"],
                    post_f2_linear_dense_vectors=dense,
                    operator_wins_vs_post_f2_linear=int(wins),
                    different_retirement_values=different,
                    maximum_retirement_absolute_difference=max_difference
                )
            )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)
    for name in ("inputs", "operators"):
        with (args.output / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report[name][0]))
            writer.writeheader()
            writer.writerows(report[name])
    print(
        "complete",
        len(report["inputs"]),
        "input summaries",
        len(report["operators"]),
        "operator comparisons",
        flush=True,
    )


if __name__ == "__main__":
    main()
