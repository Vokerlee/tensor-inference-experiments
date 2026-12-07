"""Join sparse receiving evidence and retain costs without inventing chip timing."""

import argparse
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report


def summarize(paths, trajectory=None):
    report = dict(
        status="complete",
        inputs=[],
        networks={},
        full_trajectory=None,
        limitations=[
            "Exact functional outputs do not establish target-chip speed or energy.",
            "Sparse weight reads, SUMW service, source classification, metadata and partial-result buffering remain paid resources.",
            "No per-network threshold fitting; all four fixed controls remain in the evidence.",
        ],
    )
    for path in paths:
        data = json.loads(path.read_text())
        assert data["status"] == "complete"
        network = data["network"]
        assert network not in report["networks"]
        expected = 56 if network == "sana" else 12
        assert len(data["calls"]) == expected
        totals = {}
        for call in data["calls"]:
            assert len(call["outputs"]) == 12
            modes = {}
            for o in call["outputs"]:
                assert o["all_fp32_bf16_and_source_grids_exact"]
                identity = modes.setdefault(o["mode"], o["fp32_identity"])
                assert identity == o["fp32_identity"]
                key = f"{o['mode']}/limit{o['limit']}"
                row = totals.setdefault(
                    key,
                    dict(
                        mode=o["mode"],
                        limit=o["limit"],
                        cases=0,
                        source={},
                        products={},
                        original_dense_high_vectors=0,
                        unmasked_high_vectors=0,
                        unmasked_sparse_weight_reads=0,
                    ),
                )
                row["cases"] += 1
                row["original_dense_high_vectors"] += o[
                    "original_dense_logical_high_vectors"
                ]
                row["unmasked_high_vectors"] += o["unmasked_high_dense_vectors"]
                row["unmasked_sparse_weight_reads"] += o[
                    "unmasked_sparse_weight_row_reads"
                ]
                work = o["receiver_work"]
                for target, source in [("source", "sources"), ("products", "products")]:
                    for k, v in work[source].items():
                        if type(v) is int:
                            row[target][k] = row[target].get(k, 0) + v
                assert (
                    o["host_high_dot_calls"] == work["products"]["host_high_dot_calls"]
                )
        for row in totals.values():
            assert row["cases"] == expected
            p = row["products"]
            base = totals[f"{row['mode']}/limit0"]["products"]
            assert (
                p["logical_high_array_vectors"]
                <= row["unmasked_high_vectors"]
                <= row["original_dense_high_vectors"]
            )
            low = p["logical_low_array_vectors"]
            high = p["logical_high_array_vectors"]
            row["array_vector_ratio_to_dense"] = (low + high) / (
                low + row["original_dense_high_vectors"]
            )
            row["array_vector_ratio_to_limit0"] = (low + high) / (
                low + base["logical_high_array_vectors"]
            )
            row["additional_sparse_weight_reads_vs_limit0"] = (
                p["sparse_weight_row_reads"] - base["sparse_weight_row_reads"]
            )
            row["tail_mask_saved_high_vectors"] = row["unmasked_high_vectors"] - high
        report["networks"][network] = dict(
            cases=expected, controls=list(totals.values())
        )
        report["inputs"].append(dict(network=network, sha256=digest(path)))
    if trajectory is not None:
        full = json.loads(trajectory.read_text())
        assert full["status"] == "complete"
        assert (
            full["native_matches_historical_bytes"]
            and full["native_repeat_matches_bytes"]
        )
        assert len(full["variants"]) == 2
        for v in full["variants"]:
            assert (
                v["dense_trajectory_all_identities_and_metrics_exact"]
                and len(v["calls"]) == 56
            )
        report["full_trajectory"] = dict(
            sha256=digest(trajectory),
            sparse_limit=full["sparse_limit"],
            variants=[
                dict(
                    mode=v["mode"],
                    final_identity=v["final_identity"],
                    final_relative_l2=v["final_vs_native"]["relative_l2"],
                    dense_trajectory_all_identities_and_metrics_exact=True,
                    low_vectors=sum(
                        c["receiver_work"]["products"]["logical_low_array_vectors"]
                        for c in v["calls"]
                    ),
                    high_vectors=sum(
                        c["receiver_work"]["products"]["logical_high_array_vectors"]
                        for c in v["calls"]
                    ),
                    sparse_weight_row_reads=sum(
                        c["receiver_work"]["products"]["sparse_weight_row_reads"]
                        for c in v["calls"]
                    ),
                    complement_sumw_vector_uses=sum(
                        c["receiver_work"]["products"]["complement_sumw_vector_uses"]
                        for c in v["calls"]
                    ),
                )
                for v in full["variants"]
            ],
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", nargs="+", type=Path, required=True)
    p.add_argument("--trajectory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    r = summarize(a.input, a.trajectory)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_report(a.output, r)
    print("SPARSE_COST_JOINS", [(k, v["cases"]) for k, v in r["networks"].items()])


if __name__ == "__main__":
    main()
