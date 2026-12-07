"""Preserve both the pooled opportunity and the per-operator binary-scale losses."""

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
    path = ROOT / "results/nested-binary-precision-20261207/report.json"
    audit_path = ROOT / "results/nested-binary-precision-audit-20261207/report.json"
    source, audit = load(path), load(audit_path)
    assert identity(path)["sha256"] == audit["source_sha256_report"]
    old_path = ROOT / source["comparison_report"]
    old = load(old_path)
    assert identity(old_path)["sha256"] == source["comparison_report_sha256"]
    conditions = []
    for capture in sorted({op["capture"] for op in source["operators"]}):
        cases = defaultdict(Counter)
        frontend = Counter()
        wins = Counter()
        for index, row in enumerate(source["operators"]):
            if row["capture"] != capture:
                continue
            oldrow = old["operators"][index]
            assert (oldrow["capture"], oldrow["layer"]) == (row["capture"], row["layer"])
            by_name = {c["name"]: c for c in row["cases"]}
            for case in row["cases"] + row["inherited_comparators"]:
                total = cases[case["name"]]
                total["sse"] += case["metrics"]["sum_squared_error"]
                total["output_values"] += case["metrics"]["output_values"]
                groups = case.get("groups")
                if groups is None:
                    groups = next(c["groups"] for c in oldrow["cases"] if c["name"] == case["name"])
                for group in groups:
                    for key in ("issued_vectors", "padded_vector_correction_steps", "offset_correction_vectors", "rhs_row_read_bytes"):
                        alias = key
                        if case["name"] == "zero-point8":
                            alias = {"issued_vectors": "matrix_vectors", "offset_correction_vectors": "correction_vectors"}.get(key, key)
                        total[key] += group.get(alias, 0)
            for threshold in (4, 8):
                key = f"adaptive9-s{threshold}"
                wins[key] += by_name["binary-" + key]["metrics"]["sum_squared_error"] < by_name["arbitrary-" + key]["metrics"]["sum_squared_error"]
            for group in row["frontend"]:
                for key in ("fp32_bit_decoded_values", "integer_query_values", "proposed_packed_carrier_bytes", "actual_carrier_container_bytes", "proposed_exponent_bytes"):
                    frontend[key] += group[key]
        conditions.append(dict(capture=capture, cases=dict(cases), frontend=dict(frontend), binary_wins_vs_matching_arbitrary=dict(wins)))
    destination = ROOT / "results/nested-precision-summary-v2-20261207"
    destination.mkdir(exist_ok=False)
    result = dict(status="complete", source=identity(path), audit=identity(audit_path), inherited_comparison=identity(old_path),
        conditions=conditions, audited={key: sum(row[key] for row in audit["operators"]) for key in ("source_queries_checked", "integer_outputs_checked")},
        limitations=["Pooled SSE is magnitude-weighted and not a majority vote, full-network trajectory or task accuracy.",
            "Source-query count is source-value visits across three policies; both candidate queries execute per preparation.",
            "Logical packed carrier totals are lifetime-oblivious sums, not a simultaneous buffer allocation or physical traffic.",
            "Arbitrary controls are actually replayed; affine/hybrid are hash-bound inherited frozen-source comparators."])
    (destination / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    shutil.copyfile(__file__, destination / "summarize_nested_precision.py")
    for name in ("nested-precision-state.json", "nested-precision-audit-state.json", "nested-precision-numerical.log", "nested-precision-audit.log", "nested-final-tests.log"):
        shutil.copyfile(OPS / name, destination / name)
    sys.path.insert(0, str(ROOT / "scripts"))
    from archive_campaign_directories import create
    print(create(ROOT / "results", [path.parent, audit_path.parent, destination], ROOT / "reports/statistics/2026-12-07-nested-binary-precision", hardlink_files=True))
    for row in conditions:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
