"""Summarize shared-source work and receiving quality without energy inference."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

CENTRAL = Path(__file__).resolve().parents[2]
ROOT = CENTRAL / "code/tensor-inference-experiments"
OPS = CENTRAL / ".research-local/autonomous-20261205"


def load(path):
    value = json.loads(path.read_text())
    assert value["status"] == "complete"
    return value


def identity(path):
    return dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    path = ROOT / "results/shared-normalization-frozen-20261207/report.json"
    audit_path = ROOT / "results/shared-normalization-audit-20261207/report.json"
    source, audit = load(path), load(audit_path)
    assert audit["source_sha256_report"] == identity(path)["sha256"]
    old_path = ROOT / source["comparison_report"]
    old = load(old_path)
    assert identity(old_path)["sha256"] == source["comparison_report_sha256"]
    conditions = []
    frontend_keys = (
        "current_range_values", "reciprocal_values", "fp32_normalization_products",
        "normalized_fp32_bit_decoded_values", "integer_query_values", "actual_carrier_container_bytes",
        "proposed_packed_carrier_bytes", "reference_normalized_array_bytes", "reference_candidate_code_bytes",
        "source_rows", "direct_query_words_checked", "coarse_code_differences_vs_old_divide",
        "fine_code_differences_vs_old_symmetric9",
    )
    for capture in sorted({op["capture"] for op in source["operators"]}):
        cases = defaultdict(Counter)
        frontend, wins = Counter(), Counter()
        for index, row in enumerate(source["operators"]):
            if row["capture"] != capture:
                continue
            oldrow = old["operators"][index]
            assert (oldrow["capture"], oldrow["layer"]) == (row["capture"], row["layer"])
            by_name = {case["name"]: case for case in row["cases"]}
            for case in row["cases"] + row["inherited_comparators"]:
                total = cases[case["name"]]
                total["sse"] += case["metrics"]["sum_squared_error"]
                total["output_values"] += case["metrics"]["output_values"]
                groups = case.get("groups")
                if groups is None:
                    groups = next(item["groups"] for item in oldrow["cases"] if item["name"] == case["name"])
                for group in groups:
                    for key in ("issued_vectors", "padded_vector_correction_steps", "offset_correction_vectors", "rhs_row_read_bytes"):
                        alias = key
                        if case["name"] == "zero-point8":
                            alias = {"issued_vectors": "matrix_vectors", "offset_correction_vectors": "correction_vectors"}.get(key, key)
                        total[key] += group.get(alias, 0)
            for threshold in (4, 8):
                mode = f"adaptive9-s{threshold}"
                wins[mode] += by_name["shared-" + mode]["metrics"]["sum_squared_error"] < by_name["arbitrary-" + mode]["metrics"]["sum_squared_error"]
            for group in row["frontend"]:
                frontend.update({key: group[key] for key in frontend_keys})
        conditions.append(dict(capture=capture, cases=dict(cases), frontend=dict(frontend),
            shared_wins_vs_matching_arbitrary=dict(wins)))
    report = dict(status="complete", source=identity(path), audit=identity(audit_path),
        inherited_comparison=identity(old_path), conditions=conditions,
        audited={key: sum(op[key] for op in audit["operators"]) for key in ("frontend_values_checked", "source_queries_checked", "integer_outputs_checked")},
        limitations=["Pooled SSE is magnitude-weighted; preserve individual and per-capture variation.",
            "Historical frozen plane-sum-before-inverse graph, not the current complete decoder early-inverse trajectory.",
            "Source operation and logical representation totals do not establish physical pipeline, memory or energy gains."])
    destination = ROOT / "results/shared-normalization-summary-20261207"
    destination.mkdir(exist_ok=False)
    (destination / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    shutil.copyfile(__file__, destination / "summarize_shared_normalization.py")
    for name in ("shared-normalization-frozen-state.json", "shared-normalization-audit-state.json", "shared-normalization-frozen.log", "shared-normalization-audit.log", "shared-normalization-final-tests.log"):
        shutil.copyfile(OPS / name, destination / name)
    sys.path.insert(0, str(ROOT / "scripts"))
    from archive_campaign_directories import create
    print(create(ROOT / "results", [path.parent, audit_path.parent, destination],
        ROOT / "reports/statistics/2026-12-07-shared-normalization", hardlink_files=True))
    for row in conditions:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
