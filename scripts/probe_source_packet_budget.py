"""Compare packet allocation on identical saved, audited raw source rows.

No labels or model are used. This is a local sampled-source pilot, not a
full-network evaluation, deployed stream, physical traffic or energy result.
"""

import argparse
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from campaign_source_audit import verify_source
from experiment_evidence import complete_report, save_report, source_provenance
from integer_packet_budget import observe, select
from linear_pair_storage import linear_steps
from projection_probe_data import arrays

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    report, audit = complete_report(args.evidence), complete_report(args.audit)
    verify_source(report, ROOT)
    if audit["evidence_sha256"] != digest(args.evidence / "report.json"):
        raise ValueError("parent audit binding differs")
    case = next(c for c in report["cases"] if c["case"] == "fine8")
    if (
        report["settings"].get("grn_storage_group", 256) != 128
        or report["settings"].get("grn_storage_policy", "fine8") != "fine8"
    ):
        raise ValueError("a fine128-source control is required")
    data = arrays(args.evidence, case)
    sources, rows = [], []
    for call in case["grn_calls"]:
        if "sample_source" not in call["array_keys"]:
            continue
        key = call["array_keys"]["sample_source"]
        raw = data[key]
        if array_identity(raw) != call["array_identities"]["sample_source"]:
            raise ValueError("raw source identity differs")
        if raw.shape[-1] % 128:
            raise ValueError("whole128-value source packets required")
        cells = raw.reshape(-1, 128)
        scales = linear_steps(np.abs(cells).max(-1), 127)
        fine = np.rint(cells / scales[:, None]).astype(np.int8)
        rows.append(
            {
                "layer": call["layer"],
                "input_index": call["input_index"],
                "sample_indices": data[call["array_keys"]["sample_indices"]].tolist(),
                "packets": len(fine),
            }
        )
        sources.append(fine)
    fine = np.concatenate(sources).reshape(-1, 1, 128)
    stats = observe(fine)
    norm = stats[..., 0].sum(-1, dtype=np.uint64)
    e4 = stats[..., 1].sum(-1, dtype=np.uint64)
    e6 = stats[..., 2].sum(-1, dtype=np.uint64)
    output = {"fine_codes": fine, "cell_statistics": stats}
    comparisons = []
    for exponent in range(2, 9):
        selected = select(stats, tolerance_bits=exponent)
        budget = selected["budget_squared_codes"]
        whole_width = np.full(len(fine), 8, dtype=np.uint8)
        whole_width[e6 <= budget] = 6
        whole_width[e4 <= budget] = 4
        whole_bytes = whole_width.astype(np.uint16) * 16 + 5
        pooled_bytes = selected["source_code_bytes"].astype(np.uint16) + 5
        if (pooled_bytes > whole_bytes).any():
            raise ValueError(
                "pooled allocation lost to its feasible whole-packet action"
            )
        prefix = f"t{exponent}_"
        output.update({prefix + key: value for key, value in selected.items()})
        output[prefix + "whole_width"] = whole_width
        comparisons.append(
            {
                "tolerance_bits": exponent,
                "packets": len(fine),
                "whole_packet_code_scale_tag_bytes": int(whole_bytes.sum()),
                "pooled_packet_code_scale_tag_bytes": int(pooled_bytes.sum()),
                "fine8_code_scale_bytes": len(fine) * 132,
                "fixed6_code_scale_bytes": len(fine) * 100,
                "additional_saving_vs_whole_fraction": float(
                    1 - pooled_bytes.sum() / whole_bytes.sum()
                ),
                "strictly_smaller_packets": int((pooled_bytes < whole_bytes).sum()),
                "pooled_increment_squared_codes": int(
                    selected["increment_squared_codes"].sum()
                ),
                "fine_squared_codes": int(norm.sum()),
            }
        )
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / "packets.npz"
    np.savez_compressed(target, **output)
    save_report(
        args.output / "report.json",
        {
            "status": "complete",
            "scope": __doc__,
            **source_provenance(
                ROOT,
                (
                    "probe_source_packet_budget.py",
                    "integer_packet_budget.py",
                    "integer_precision_budget.py",
                    "linear_pair_storage.py",
                    "array_evidence_audit.py",
                    "campaign_source_audit.py",
                    "experiment_evidence.py",
                    "projection_probe_data.py",
                ),
            ),
            "parent_campaign": args.evidence.name,
            "parent_report_sha256": digest(args.evidence / "report.json"),
            "parent_audit_sha256": digest(args.audit / "report.json"),
            "source_rows": rows,
            "comparisons": comparisons,
            "arrays": target.name,
            "arrays_sha256": digest(target),
            "array_identities": {
                key: array_identity(value) for key, value in output.items()
            },
            "cost_contract": {
                "common_scale_bytes": 4,
                "cell_mode_bytes_per_packet": 1,
                "cells_per_packet": 4,
                "values_per_cell": 32,
                "whole_packet_values": 128,
                "dp_cost_states": 9,
                "valid_dp_transitions": 48,
                "counted_packed_observer_bits_per_packet": 164,
                "scope": "Code, scale and tag payload only; no bank alignment, source buffering, deployed lookup/reduction logic or DP pipeline is included",
            },
        },
    )
    print(comparisons, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
