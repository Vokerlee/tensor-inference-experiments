"""Check SANA frozen/trajectory evidence joins and summarize retained controls."""

import argparse
import json
from math import sqrt
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report
from probe_sana_ragged_mean import MODES


def load(path):
    report = json.loads(path.read_text())
    assert report["status"] == "complete"
    return report


def audit(receivers, trajectory, repeat):
    local = load(receivers)
    full = load(trajectory)
    check = load(repeat)
    assert len(local["calls"]) == 56 and len(local["weights"]) == 28
    assert set(local["modes"]) == set(MODES) == set(full["modes"])
    assert (
        local["parent_report_sha256"]
        == full["parent_report_sha256"]
        == check["parent_report_sha256"]
    )
    for r in (full, check):
        assert r["native_matches_historical_bytes"] and r["native_repeat_matches_bytes"]
        assert len(r["native_sample_gates"]) == 56
        assert r["native_final_identity"] == full["native_final_identity"]
        assert r["native_prediction_identities"] == full["native_prediction_identities"]
        assert r["native_step_identities"] == full["native_step_identities"]
    calls = sorted(local["calls"], key=lambda c: c["capture_call"])
    assert [c["capture_call"] for c in calls] == list(range(56))
    grids = {w["block"]: w["weight_grid_sha256"] for w in local["weights"]}
    variants = {v["mode"]: v for v in full["variants"]}
    for c in calls:
        assert (
            c["block"] == c["capture_call"] % 28
            and c["step"] == c["capture_call"] // 28
        )
        assert {o["mode"] for o in c["outputs"]} == set(MODES)
        for o in c["outputs"]:
            assert o["weight_grid_sha256"] == grids[c["block"]]
            assert o["valid_k_per_group"] == [256] * 11 + [64]
            assert o["zero_weight_k_padding"] == 192 and o["zero_weight_n_padding"] == 0
            assert o["logical_source_rows"] == 16 * 12
            assert o["executed_prepared_source_rows"] == 32 * 12
            assert o["additional_matrix_products_for_mean_correction"] == 0
    for v in variants.values():
        assert len(v["calls"]) == 56
        for number, c in enumerate(v["calls"]):
            assert c["block"] == number % 28
            assert c["weight_grid_sha256"] == grids[c["block"]]
            assert c["valid_k_per_group"] == [256] * 11 + [64]
            assert (
                c["logical_source_rows"]
                == c["executed_prepared_source_rows"]
                == 1024 * 12
            )
            assert c["logical_low_dot_row_vectors"] == 1024 * 12 * 9
            assert c["host_low_dot_calls"] == 8 * 12 * 9
            assert c["host_high_dot_calls"] == (8 * 12 * 9 if c["bits"] == 9 else 0)
            assert c["additional_matrix_products_for_mean_correction"] == 0
    repeated = []
    for v in check["variants"]:
        original = variants[v["mode"]]
        # Includes complete source/grid/offset/output hashes for all56 calls,
        # per-step prediction/state metrics, and final output identity.
        assert v == original
        repeated.append(v["mode"])
    assert set(repeated) == {"a8-valid-mean", "a9"}
    summary = []
    for name in MODES:
        outputs = [next(o for o in c["outputs"] if o["mode"] == name) for c in calls]
        base = (
            "a9" if name.startswith("a9") else "a8" if name.startswith("a8") else "w8"
        )
        base_outputs = [
            next(o for o in c["outputs"] if o["mode"] == base) for c in calls
        ]
        sse = sum(o["fp32_vs_native_real"]["sum_squared_error"] for o in outputs)
        baseline = sum(
            o["fp32_vs_native_real"]["sum_squared_error"] for o in base_outputs
        )
        summary.append(
            dict(
                mode=name,
                frozen_fp32_squared_error=sse,
                frozen_fp32_error_norm_ratio_to_plain=sqrt(sse / baseline),
                frozen_gate_weighted_squared_error=sum(
                    o["fp32_vs_native_real"]["fixed_gate_weighted_squared_error"]
                    for o in outputs
                ),
                frozen_bf16_vs_native_squared_error=sum(
                    o["bf16_vs_captured_native"]["sum_squared_error"] for o in outputs
                ),
                final_relative_l2=variants[name]["final_vs_native"]["relative_l2"],
                prediction_relative_l2=[
                    x["relative_l2"] for x in variants[name]["predictions_vs_native"]
                ],
                state_relative_l2=[
                    x["relative_l2"] for x in variants[name]["steps_vs_native"]
                ],
            )
        )
    return dict(
        status="complete",
        input_sha256={
            "receivers": digest(receivers),
            "trajectory": digest(trajectory),
            "repeat": digest(repeat),
        },
        frozen_calls=56,
        full_calls_per_mode=56,
        modes=len(MODES),
        repeated_variants_exact=repeated,
        modes_summary=summary,
        limitations=[
            "Evidence-join audit, not an independent neural-network implementation.",
            "Final latent errors for one prompt/seed do not establish perceptual acceptance or energy savings.",
            "W8 original-source control is neither isolated weight noise nor a lower error bound.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receivers", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--repeat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.receivers, args.trajectory, args.repeat)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_report(args.output, result)
    print(
        "SANA_EVIDENCE_JOINS",
        result["frozen_calls"],
        result["modes"],
        result["repeated_variants_exact"],
    )


if __name__ == "__main__":
    main()
