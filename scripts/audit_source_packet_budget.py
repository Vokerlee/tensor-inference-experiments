"""Independent exhaustive allocation audit; no observer or selector imports.

Rebuild fine codes from parent raw samples, every candidate's integer error,
and the optimal cost/error/tag tuple among all81 allocations. The parent model
execution and unsampled sources remain inherited, not full-model certification.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from campaign_source_audit import verify_source
from experiment_evidence import complete_report, save_report, source_provenance
from projection_probe_data import arrays

ROOT = Path(__file__).resolve().parents[1]


def require(value, message):
    if not value:
        raise ValueError(message)


def run(args):
    evidence = complete_report(args.evidence)
    verify_source(evidence, ROOT)
    parent, audit = complete_report(args.parent), complete_report(args.parent_audit)
    parent_hash = digest(args.parent / "report.json")
    require(
        evidence["parent_report_sha256"] == parent_hash
        and evidence["parent_audit_sha256"] == digest(args.parent_audit / "report.json")
        and audit["evidence_sha256"] == parent_hash,
        "parent binding differs",
    )
    data = arrays(args.evidence, evidence)
    require(
        set(data) == set(evidence["array_identities"]), "packet array inventory differs"
    )
    for key in data:
        require(
            array_identity(data[key]) == evidence["array_identities"][key],
            "packet array identity differs",
        )
    case = next(c for c in parent["cases"] if c["case"] == "fine8")
    parent_data = arrays(args.parent, case)
    captured, inventory = [], []
    for call in case["grn_calls"]:
        if "sample_source" not in call["array_keys"]:
            continue
        raw = parent_data[call["array_keys"]["sample_source"]]
        require(
            array_identity(raw) == call["array_identities"]["sample_source"],
            "raw source identity differs",
        )
        cells = raw.reshape(-1, 128)
        exact = np.max(np.abs(cells), axis=-1).astype(np.float64) / 127
        exact = np.where(exact > 0, exact, 1)
        step = exact.astype(np.float32)
        step = np.where(
            step.astype(np.float64) < exact,
            np.nextafter(step, np.float32(np.inf)),
            step,
        )
        captured.append(np.rint(cells / step[:, None]).astype(np.int8))
        inventory.append(
            {
                "layer": call["layer"],
                "input_index": call["input_index"],
                "sample_indices": parent_data[
                    call["array_keys"]["sample_indices"]
                ].tolist(),
                "packets": len(cells),
            }
        )
    fine = np.concatenate(captured).reshape(-1, 1, 128)
    require(
        fine.tobytes() == data["fine_codes"].tobytes()
        and inventory == evidence["source_rows"],
        "fine source/inventory binding differs",
    )
    cells = fine.reshape(-1, 4, 32).astype(np.int32)
    energies = []
    for bits in (4, 6, 8):
        stride = 1 << (8 - bits)
        codes = np.clip(
            np.rint(cells.astype(np.float64) / stride),
            -(1 << (bits - 1)),
            (1 << (bits - 1)) - 1,
        )
        energies.append(np.square(stride * codes - cells).sum(-1).astype(np.uint32))
    norms = np.square(cells).sum(-1, dtype=np.uint32)
    stats = np.stack((norms, energies[0], energies[1]), axis=-1)
    require(np.array_equal(stats, data["cell_statistics"]), "cell statistics differ")
    norm = norms.sum(-1, dtype=np.uint64)
    candidates = []
    for modes in product(range(3), repeat=4):
        error = sum(energies[m][:, i].astype(np.uint64) for i, m in enumerate(modes))
        candidates.append(
            (64 + 8 * sum(modes), error, sum(m << (2 * i) for i, m in enumerate(modes)))
        )
    require(
        [row["tolerance_bits"] for row in evidence["comparisons"]] == list(range(2, 9)),
        "tolerance inventory differs",
    )
    for record in evidence["comparisons"]:
        j = record["tolerance_bits"]
        budget = (norm - (norm + 8191) // 8192) >> (2 * j)
        best_cost = np.full(len(fine), 1000, dtype=np.uint16)
        best_error = np.full(len(fine), 1 << 60, dtype=np.uint64)
        best_tag = np.full(len(fine), 256, dtype=np.uint16)
        for cost, error, tag in candidates:
            better = (error <= budget) & (
                (cost < best_cost)
                | (
                    (cost == best_cost)
                    & (
                        (error < best_error)
                        | ((error == best_error) & (tag < best_tag))
                    )
                )
            )
            best_cost = np.where(better, cost, best_cost)
            best_error = np.where(better, error, best_error)
            best_tag = np.where(better, tag, best_tag)
        for key, expected in (
            ("source_code_bytes", best_cost),
            ("increment_squared_codes", best_error),
            ("mode_byte", best_tag),
            ("budget_squared_codes", budget),
        ):
            require(
                np.array_equal(data[f"t{j}_{key}"], expected),
                "packet optimum differs: " + key,
            )
        whole = np.full(len(fine), 8, dtype=np.uint8)
        whole[energies[1].sum(-1, dtype=np.uint64) <= budget] = 6
        whole[energies[0].sum(-1, dtype=np.uint64) <= budget] = 4
        require(
            np.array_equal(whole, data[f"t{j}_whole_width"]),
            "whole-packet control differs",
        )
        whole_bytes, pooled_bytes = whole.astype(np.uint16) * 16 + 5, best_cost + 5
        fields = {
            "packets": len(fine),
            "whole_packet_code_scale_tag_bytes": int(whole_bytes.sum()),
            "pooled_packet_code_scale_tag_bytes": int(pooled_bytes.sum()),
            "fine8_code_scale_bytes": len(fine) * 132,
            "fixed6_code_scale_bytes": len(fine) * 100,
            "additional_saving_vs_whole_fraction": float(
                1 - pooled_bytes.sum() / whole_bytes.sum()
            ),
            "strictly_smaller_packets": int((pooled_bytes < whole_bytes).sum()),
            "pooled_increment_squared_codes": int(best_error.sum()),
            "fine_squared_codes": int(norm.sum()),
        }
        require(
            all(record[key] == value for key, value in fields.items()),
            "packet comparison ledger differs",
        )
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        {
            "status": "complete",
            "scope": __doc__,
            **source_provenance(
                ROOT,
                (
                    "audit_source_packet_budget.py",
                    "array_evidence_audit.py",
                    "campaign_source_audit.py",
                    "experiment_evidence.py",
                    "projection_probe_data.py",
                ),
            ),
            "evidence_sha256": digest(args.evidence / "report.json"),
            "packets": len(fine),
            "allocations_per_packet_and_tolerance": 81,
            "tolerances": 7,
            "all_optima_and_ledgers_match": True,
        },
    )
    print("Exhaustively audited", len(fine), "packets at seven tolerances", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--parent-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
