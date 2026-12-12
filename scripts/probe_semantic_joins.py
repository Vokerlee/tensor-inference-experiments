"""One fixed real-operand semantic-join pilot; no model forward or timing claim."""

import argparse
import json
from pathlib import Path
import platform

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from native_join_arithmetic import matrix_pair, source_bounds
from sana_prefix_source import (INPUT_PATH, INPUT_SHA, bf16_weights, fetch_weight_slice,
                                inputs, windows)
from semantic_join_certificates import bf16, certify, encode, observer_update


ROOT = Path(__file__).resolve().parents[1]
POSITIONS = ((0, 0), (0, 31), (15, 15), (31, 31))
BOUNDS = ("weighted", "cauchy", "combined", "diagnostic")
FLAGS = ("raw_box", "exact_max", "complete_update", "mode_only", "header", "data", "joint")
SOURCES = ("native_join_arithmetic.py", "semantic_join_certificates.py", "semantic_join_oracle.py",
           "probe_semantic_joins.py", "audit_semantic_joins.py", "sana_prefix_source.py",
           "bf16_observation_contract.py", "experiment_evidence.py", "array_evidence_audit.py")


def preserve(directory, name, arrays):
    path = directory / name
    np.savez_compressed(path, **arrays)
    return dict(arrays=name, sha256=digest(path), bytes=path.stat().st_size)


def truth(values, bits):
    converted = bf16(values)
    codes, exponents, reconstructed = encode(converted, bits)
    maximum = np.abs(converted).max(axis=1)
    state, mode = observer_update(maximum)
    return dict(values=converted, codes=codes, exponents=exponents,
                reconstructed=reconstructed, maximum=maximum, state=state, mode=mode)


def run(output, temporary):
    output.resolve().relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, status="running", provenance=source_provenance(ROOT, SOURCES),
                  python=platform.python_version(), numpy=np.__version__,
                  source_input=dict(path=str(INPUT_PATH), sha256=INPUT_SHA, after_scaling=True,
                                    rescaling_applied=False),
                  positions=[list(value) for value in POSITIONS], rows=16, real_K=288,
                  physical_K=384, real_K_parts=[128, 128, 32], columns=1024, N_panel=128,
                  controller=dict(prior_state=1.0, previous_mode=0, lower=0.5, upper=2.0,
                                  update="Q16(RN32(RN32(s/2)+RN32(A/2)))"),
                  claims=dict(model_execution=False, task_quality=False, energy=False,
                              hardware_timing=False, closed_loop_trajectory=False,
                              existing_native_INT_modes=False, novelty=False),
                  truths=[], gates=[])
    save_report(output / "report.json", report)
    report["weight_source"] = fetch_weight_slice(temporary)
    save_report(output / "report.json", report)
    all_windows = windows(inputs(ROOT))
    left = np.stack([all_windows[image, y, x] for image in range(4) for y, x in POSITIONS])
    right = bf16_weights(temporary).view(np.float32)
    left, right = np.pad(left, [(0, 0), (0, 96)]), np.pad(right, [(0, 96), (0, 0)])
    try:
        reference, candidate, arithmetic = matrix_pair(left, right)
        bounds = source_bounds(left, right)
        report["arithmetic"] = arithmetic
        report["base"] = preserve(output, "base.npz", dict(left=left, reference=reference,
                                                           candidate=candidate, **bounds))
        # These are explicit scalar-payload/work counts for the declared model,
        # not allocations, memory transactions, pipeline throughput or energy.
        report["summary_work"] = dict(
            weight_max_comparisons=384 * 8 * 127,
            weight_norm_squares=384 * 1024, weight_norm_tree_additions=511 * 1024,
            weight_norm_roots=1024, prepared_beta_values=384 * 8,
            prepared_column_norm_values=1024, prepared_payload_bytes=(384 * 8 + 1024 + 1) * 4,
            weighted_live_products=16 * 384 * 8, weighted_live_tree_additions=16 * 511 * 8,
            live_row_norm_squares=16 * 384, live_row_norm_tree_additions=16 * 511,
            live_row_norm_roots=16, cauchy_live_norm_products=16 * 1024,
            weighted_coefficient_products=16 * 8,
            cauchy_coefficient_products=16 * 1024,
            diagnostic_coefficient_products=16 * 1024,
            combined_minimum_queries=16 * 1024,
            diagnostic_absolute_products=16 * 384 * 1024,
            diagnostic_tree_additions=16 * 511 * 1024,
            notes=["Counts include explicit known-zero physical padding and binary-tree padding.",
                   "Weighted row coefficients are replicated in the retained per-output evidence; a live implementation stores one value per row/panel.",
                   "Absolute values, endpoint conversion/checking, metadata service, retention, fallback and native encoding remain additional costs.",
                   "The diagnostic absolute-product allowance is not a cheap observer."])
        for bits in (4, 8):
            for panel in range(8):
                selected = slice(panel * 128, (panel + 1) * 128)
                h, c = truth(reference[:, selected], bits), truth(candidate[:, selected], bits)
                record = preserve(output, f"truth-b{bits}-n{panel}.npz",
                                  {**{"reference_" + key: value for key, value in h.items()},
                                   **{"candidate_" + key: value for key, value in c.items()}})
                record.update(bits=bits, panel=panel,
                              actual_code_mismatches=int((h["codes"] != c["codes"]).sum()),
                              actual_header_mismatches=int((h["exponents"] != c["exponents"]).sum()),
                              actual_state_mismatches=int((h["state"] != c["state"]).sum()),
                              actual_mode_mismatches=int((h["mode"] != c["mode"]).sum()))
                report["truths"].append(record)
                for name in BOUNDS:
                    arrays = certify(candidate[:, selected], bounds[name][:, selected], bits)
                    record = preserve(output, f"gate-{name}-b{bits}-n{panel}.npz", arrays)
                    record.update(bound=name, bits=bits, panel=panel,
                                  counts={flag: int(arrays[flag].sum()) for flag in FLAGS},
                                  joint_without_raw=int((arrays["joint"] & ~arrays["raw_box"]).sum()),
                                  update_without_exact_max=int((arrays["complete_update"] & ~arrays["exact_max"]).sum()))
                    report["gates"].append(record)
        report["summary"] = [dict(bound=name, bits=bits, panels=128,
            **{flag: sum(row["counts"][flag] for row in report["gates"]
                        if row["bound"] == name and row["bits"] == bits) for flag in FLAGS},
            joint_without_raw=sum(row["joint_without_raw"] for row in report["gates"]
                                  if row["bound"] == name and row["bits"] == bits),
            update_without_exact_max=sum(row["update_without_exact_max"] for row in report["gates"]
                                         if row["bound"] == name and row["bits"] == bits))
            for name in BOUNDS for bits in (4, 8)]
    except ValueError as error:
        report.update(status="invalid-domain", domain_error=str(error))
        save_report(output / "report.json", report)
        raise
    report["status"] = "complete"
    save_report(output / "report.json", report)
    print(json.dumps(dict(status=report["status"], summary=report["summary"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temporary", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.output, arguments.temporary)


if __name__ == "__main__":
    main()
