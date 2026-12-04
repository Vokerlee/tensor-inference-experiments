"""Summarize audited whole-network GRN outcomes and repeated-input consistency.

Size counters are retained-format alternatives, not physical transfers/energy.
Shared20/100 inputs are checked by file and processed-image identities, never
treated as independent samples. No model or producer wrapper is imported.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def quality(values, labels, reference):
    actual, original = values.argmax(-1), reference.argmax(-1)
    correct, prior_correct = actual == labels, original == labels
    error = values.astype(np.float64) - reference.astype(np.float64)
    return dict(
        correct=int(correct.sum()),
        agreement=int((actual == original).sum()),
        gained=int((correct & ~prior_correct).sum()),
        lost=int((~correct & prior_correct).sum()),
        changed_both_wrong=int(
            ((actual != original) & ~correct & ~prior_correct).sum()
        ),
        relative_l2=float(
            np.linalg.norm(error) / np.linalg.norm(reference.astype(np.float64))
        ),
        rmse=float(np.sqrt(np.mean(error**2))),
        per_input_rmse=np.sqrt(np.mean(error**2, axis=-1)).tolist(),
    )


def storage(calls):
    lossless, hybrid_lossless = [], []
    hybrid = bool(calls) and all("effective_case" in row for row in calls)
    for row in calls:
        codec = row["same_source_lossless_bf16_count"]
        size = (
            row["raw_bf16_source_bytes"]
            if codec is None
            else codec["sequential_bytes"] + codec["plane_index_bytes"]
        )
        lossless.append(size)
        hybrid_lossless.append(
            row["prebarrier_retained_format_bytes"]
            if row.get("effective_case") == "early8-w"
            else size
        )
    return dict(
        retained_format_sum_bytes=sum(
            row["prebarrier_retained_format_bytes"] for row in calls
        ),
        retained_format_max_bytes=max(
            (row["prebarrier_retained_format_bytes"] for row in calls), default=0
        ),
        same_source_lossless_bf16_sum_bytes=sum(lossless),
        same_source_lossless_bf16_max_bytes=max(lossless, default=0),
        hybrid_with_lossless_late_count_only_sum_bytes=(
            sum(hybrid_lossless) if hybrid else None
        ),
        hybrid_with_lossless_late_count_only_max_bytes=(
            max(hybrid_lossless, default=0) if hybrid else None
        ),
        current_weight_prepared_values=sum(
            row["current_weight_quantized_values"] for row in calls
        ),
        current_matrix_quantized_values=sum(
            row["current_matrix_quantized_values"] for row in calls
        ),
        early_source_quantized_values=sum(
            row["prebarrier_quantized_values"] for row in calls
        ),
    )


def load(evidence, audit):
    report, checked = (json.loads(path.read_text()) for path in (evidence, audit))
    assert report["status"] == checked["status"] == "complete"
    assert not report["experiments"]["dirty"] and not checked["experiments"]["dirty"]
    assert (
        report["native_after_matches_bytes"]
        and checked["native_restore_byte_identical"]
    )
    assert checked["parent"]["sha256"] == digest(evidence)
    assert [row["case"] for row in report["cases"]] == [
        row["case"] for row in checked["cases"]
    ]
    values, labels = {}, None
    for row in report["cases"]:
        assert row["status"] == "complete"
        path = ROOT / row["arrays"]
        assert digest(path) == row["arrays_sha256"]
        with np.load(path, allow_pickle=False) as data:
            values[row["case"]] = data["logits"].copy()
            if labels is None:
                labels = data["labels"].copy()
            else:
                np.testing.assert_array_equal(labels, data["labels"])
    assert len(labels) == len(report["dataset"]["manifest"])
    return report, values, labels


def key(item):
    return item["sha256"], item["processed_identity"]["sha256"]


def subset(smaller, bigger):
    left, a, labels_a = smaller
    right, b, labels_b = bigger
    positions = {
        key(item): index for index, item in enumerate(right["dataset"]["manifest"])
    }
    assert len(positions) == len(right["dataset"]["manifest"])
    matched = [positions[key(item)] for item in left["dataset"]["manifest"]]
    np.testing.assert_array_equal(labels_a, labels_b[matched])
    common = sorted(set(a) & set(b))
    calls = 0
    for case in common:
        assert a[case].tobytes() == b[case][matched].tobytes(), case
        old = next(row for row in left["cases"] if row["case"] == case)
        new = next(row for row in right["cases"] if row["case"] == case)
        for i, j in enumerate(matched):
            old_calls = [row for row in old["calls"] if row["input_index"] == i]
            new_calls = [row for row in new["calls"] if row["input_index"] == j]
            assert len(old_calls) == len(new_calls)
            for x, y in zip(old_calls, new_calls, strict=True):
                xx = {
                    k: v
                    for k, v in x.items()
                    if k not in ("input_index", "trace_prefix")
                }
                yy = {
                    k: v
                    for k, v in y.items()
                    if k not in ("input_index", "trace_prefix")
                }
                assert xx == yy, (case, i, x["layer"])
                calls += 1
    return dict(
        smaller_inputs=len(matched),
        larger_inputs=len(positions),
        matched_larger_indices=matched,
        common_cases=common,
        all_common_logits_byte_identical=True,
        matching_receiving_call_records=calls,
        independent_holdout=False,
    )


def summarize(bundle):
    report, values, labels = bundle
    native, fixed = values["native"], values["weights8"]
    result = []
    for row in report["cases"]:
        result.append(
            dict(
                case=row["case"],
                versus_native=quality(values[row["case"]], labels, native),
                versus_fixed_weight=quality(values[row["case"]], labels, fixed),
                storage=storage(row["calls"]),
                calls=len(row["calls"]),
            )
        )
    sorted_native = np.sort(native.astype(np.float64), axis=-1)
    return dict(
        inputs=len(labels),
        native_top1_margins=(sorted_native[:, -1] - sorted_native[:, -2]).tolist(),
        cases=result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smaller", type=Path, required=True)
    parser.add_argument("--smaller-audit", type=Path, required=True)
    parser.add_argument("--larger", type=Path, required=True)
    parser.add_argument("--larger-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    small, large = load(args.smaller, args.smaller_audit), load(
        args.larger, args.larger_audit
    )
    repeated = subset(small, large)
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parents=[
                dict(report=str(path.resolve().relative_to(ROOT)), sha256=digest(path))
                for path in (
                    args.smaller,
                    args.smaller_audit,
                    args.larger,
                    args.larger_audit,
                )
            ],
            repeated=repeated,
            smaller=summarize(small),
            larger=summarize(large),
            limitations=[
                "Observed correctness gains are not population improvement",
                "Every codec size alternative is on that path's own actual source",
                "Lossless-late hybrid is a count-only layout alternative, not a separately timed network",
                "Source footprint excludes producer-order delays, concurrent operands, scratch, ports and physical transaction rounding",
            ]
        ),
    )
    print(repeated, flush=True)


if __name__ == "__main__":
    main()
