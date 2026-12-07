"""Portable saved-statistics audit; does not re-execute quantizers or the network."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def analyze(root, source):
    report = json.loads(source.read_text())
    assert report["status"] == "complete" and report["full_12_operator_coverage"]
    assert len(report["operators"]) == 12
    assert len({(op["capture"], op["layer"]) for op in report["operators"]}) == 12
    commit = report["experiments"]["commit"]
    assert not report["experiments"]["dirty"]
    for name, checksum in report["source_sha256"].items():
        blob = subprocess.check_output(
            ["git", "show", f"{commit}:scripts/{name}"], cwd=root
        )
        assert hashlib.sha256(blob).hexdigest() == checksum
    for name, checksum in report["inputs"].items():
        assert digest(root / name) == checksum
    expected = json.loads(
        (
            root / "results/post-controls-batch-matched48-20261207/report.json"
        ).read_text()
    )
    identities = {
        (op["capture"], op["layer"]): op["cases"][0]["output_identity"]
        for op in expected["operators"]
    }
    names = [c["case"] for c in report["operators"][0]["cases"]]
    assert len(names) == len(set(names)) == 8
    baseline = sum(
        op["cases"][0]["metrics"]["sum_squared_error"] for op in report["operators"]
    )
    unique_weights = {}
    for op in report["operators"]:
        assert op["baseline_bitwise_verified"]
        assert (
            op["cases"][0]["output_identity"] == identities[op["capture"], op["layer"]]
        )
        assert [c["case"] for c in op["cases"]] == names
        weight = op["weight_preparation"]
        if op["layer"] in unique_weights:
            assert weight == unique_weights[op["layer"]]
        unique_weights[op["layer"]] = weight
        for case in op["cases"]:
            m = case["metrics"]
            w = case["work"]
            assert abs(
                sum(m["region_squared_errors"]) - m["sum_squared_error"]
            ) <= 1e-8 * max(1, m["sum_squared_error"])
            assert len(m["region_squared_errors"]) == 16
            assert w["independent_dot_words_checked"] == 16 * 64 * 512 * 2
            assert w["low_array_vectors"] == 16 * 64 * 4 * 2
            assert w["source_range_values"] == 16 * 64 * 512
    rows = []
    for index, name in enumerate(names):
        cases = [op["cases"][index] for op in report["operators"]]
        work = {key: sum(c["work"][key] for c in cases) for key in cases[0]["work"]}
        error = sum(c["metrics"]["sum_squared_error"] for c in cases)
        counts = (
            "inverse_fp32_additions",
            "source_scale_products",
            "weight_scale_products",
            "k_integer_additions",
            "k_fp32_additions",
        )
        stage = sum(work[k] for k in counts)
        row = dict(
            case=name,
            pooled_sse=error,
            pooled_sse_ratio=error / baseline,
            operator_wins_against_local_affine8=sum(
                c["metrics"]["sum_squared_error"]
                < op["cases"][0]["metrics"]["sum_squared_error"]
                for c, op in zip(cases, report["operators"])
            ),
            paired_region_wins_against_local_affine8=sum(
                a < b
                for c, op in zip(cases, report["operators"])
                for a, b in zip(
                    c["metrics"]["region_squared_errors"],
                    op["cases"][0]["metrics"]["region_squared_errors"],
                )
            ),
            output_words=sum(
                c["output_identity"]["shape"][0] * c["output_identity"]["shape"][1] * 16
                for c in cases
            ),
            changed_words_from_local_control=sum(
                c["changed_words_from_local_control"] for c in cases
            ),
            output_stage_scalar_operations=stage,
            output_stage_operations_per_array_vector=stage / work["low_array_vectors"],
            sparse_rhs_logical_row_read_bytes=work["sparse_128_lane_steps"] * 128,
            fixed_array_egress_bytes=work["low_array_vectors"] * 512,
            work=work,
        )
        rows.append(row)
    old_count = rows[0]["output_stage_scalar_operations"]
    for row in rows:
        row["output_stage_scalar_count_reduction"] = (
            1 - row["output_stage_scalar_operations"] / old_count
        )
    old_weight = sum(w["local_weight_sse"] for w in unique_weights.values())
    common_weight = sum(w["common_weight_sse"] for w in unique_weights.values())
    return dict(
        status="complete",
        source_report=str(source.relative_to(root)),
        source_report_sha256=digest(source),
        verified_source_commit=commit,
        source_git_blobs_verified=len(report["source_sha256"]),
        independent_saved_baseline_words_checked=12 * 16 * 512 * 16,
        weight_kernels=len(unique_weights),
        weight_sse_ratio=common_weight / old_weight,
        cases=rows,
        maximum_probe_rss_kib=report["maximum_rss_kib"],
        same_codes_placement_squared_change=sum(
            op["cases"][3]["squared_change_from_same_codes_early_inverse"]
            for op in report["operators"]
        ),
        limitations=[
            "Saved-statistics/Git-binding audit only; source-code independent dot checks and original output hashes were executed by the source probe, not rerun here.",
            "Twelve frozen operators/two captures, not twelve independent networks or final image quality.",
            "Scalar output-stage counts mix typed integer additions, FP32 additions and products without energy weighting; input transforms, conversions, controller, offsets, HIGH work and memory costs remain separate.",
            "No physical schedule, SRAM ports, NPU cycles/energy or new-algorithm novelty demonstrated.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.repository.resolve()
    result = analyze(root, args.source.resolve())
    result["analysis_sha256"] = digest(Path(__file__))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "source_git_blobs_verified",
                    "independent_saved_baseline_words_checked",
                    "weight_sse_ratio",
                    "maximum_probe_rss_kib",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
