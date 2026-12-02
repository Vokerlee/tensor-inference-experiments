"""Check actual last-projection coverage and sampled source-retention conditions."""

import argparse
import hashlib
import json
from math import ceil, prod
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    capture = json.loads((args.capture / "report.json").read_text())
    probe = json.loads((args.probe / "report.json").read_text())
    profile = json.loads(args.profile.read_text())
    assert capture["status"] == probe["status"] == "complete"
    assert capture["settings"]["steps"] == profile["component_calls"]["denoiser"] == 2
    point = [
        r
        for r in profile["components"]["denoiser"]["matrix_shapes"]
        if ".ff.conv_point" in r["name"]
    ]
    actual = [
        (
            prod(c["input_shape"][0:1] + c["input_shape"][2:]),
            c["input_shape"][1],
            c["output_shape"][1],
        )
        for c in capture["calls"]
    ]
    expected = [(r["M"], r["K"], r["N"]) for r in point] * 2
    assert actual == expected
    total = sum(m * k * n for m, k, n in actual)
    denoiser = profile["components"]["denoiser"]["geometry"]["matrix_and_conv_macs"] * 2
    full = profile["totals"]["matrix_and_conv_macs"]
    rows = sum(c["rows"] for c in probe["calls"])
    policies = []
    for tolerance in probe["settings"]["tolerances"]:
        any_low = all_low = selected_windows = window_count = 0
        baseline_vectors = proposed_vectors = 0
        for c in probe["calls"]:
            with np.load(args.probe / c["arrays"]) as z:
                selected = z[f"accepted_{tolerance}"]
            any_low += int(np.any(selected, axis=1).sum())
            all_low += int(np.all(selected, axis=1).sum())
            selected_windows += int(selected.sum())
            window_count += selected.size
            baseline_vectors += selected.size * ceil(c["k"] / 128)
            proposed_vectors += int(selected.sum()) * ceil(c["k"] / 256) + int(
                (~selected).sum()
            ) * ceil(c["k"] / 128)
        policies.append(
            {
                "tolerance": tolerance,
                "sampled_rows": rows,
                "sampled_rows_with_any_int8_panel": any_low,
                "sampled_rows_with_all_int8_panels": all_low,
                "sampled_rows_still_requiring_bf16": rows - all_low,
                "sampled_rows_requiring_both_representations_if_materialized": any_low
                - all_low,
                "selected_int8_windows": selected_windows,
                "total_windows": window_count,
                "baseline_k128_n128_partial_vectors": baseline_vectors,
                "proposed_mixed_k256_or_k128_partial_vectors": proposed_vectors,
                "proposed_issue_vector_reduction_fraction": 1
                - proposed_vectors / baseline_vectors,
            }
        )
    result = {
        "status": "complete",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "profile_sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        "last_projection_calls": len(actual),
        "last_projection_full_macs": total,
        "complete_request_macs": full,
        "denoiser_two_call_macs": denoiser,
        "last_projection_share_of_request_macs": total / full,
        "last_projection_share_of_denoiser_macs": total / denoiser,
        "sampled_policies": policies,
        "limits": [
            "Partial-vector counts assume a proposed INT8K256/N128 mode and no switching/packing penalty",
            "If partial sums stay internal, output traffic does not fall with the number of K partials",
            "If source rows need any BF16 panels, producer-side BF16 representation may still need storage",
            "Only16rows/call sampled; no full-row mode-run statistics or whole-model extrapolation",
            "MAC coverage is not an energy fraction; MAC count itself is not reduced by changing operand precision",
        ],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "sampled_policies"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
