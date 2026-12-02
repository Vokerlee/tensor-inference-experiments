"""Select fixed residual-branch projection shapes from the audited LTX profile."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    payload = args.profile.read_bytes()
    profile = json.loads(
        gzip.decompress(payload) if args.profile.suffix == ".gz" else payload
    )
    assert profile["status"] == "complete"
    records = []
    for scope in profile["scopes"]:
        projections = scope["denoiser_one_call"]["linear_projections"]
        selected = {
            name: [r for r in projections if r["name"].endswith(suffix)]
            for name, suffix in [
                ("ffn_last", ".ff.net.2"),
                ("self_attention_out", ".attn1.to_out.0"),
                ("cross_attention_out", ".attn2.to_out.0"),
            ]
        }
        counts = {name: len(rows) for name, rows in selected.items()}
        assert len(set(counts.values())) == 1 and counts["ffn_last"] > 0
        macs = {name: sum(r["macs"] for r in rows) for name, rows in selected.items()}
        total = scope["denoiser_one_call"]["geometry"]["matrix_and_convolution_macs"]
        last = next(r for r in scope["step_cases"] if r["steps"] == 50)
        records.append(
            {
                "frames": scope["frames"],
                "height": scope["height"],
                "width": scope["width"],
                "guidance_batch": scope["denoiser_guidance_batch"],
                "projection_counts": counts,
                "selected_macs_per_call": macs,
                "denoiser_macs_per_call": total,
                "gated_ffn_plus_self_out_fraction_of_denoiser_macs": (
                    macs["ffn_last"] + macs["self_attention_out"]
                )
                / total,
                "gated_ffn_plus_self_out_fraction_of_default50_cold_request_macs": 50
                * (macs["ffn_last"] + macs["self_attention_out"])
                / last["cold_prompt_request_macs"],
                "example_shapes": {
                    name: {k: rows[0][k] for k in ("M", "K", "N")}
                    for name, rows in selected.items()
                },
            }
        )
    result = {
        "status": "complete",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "profile_sha256": hashlib.sha256(payload).hexdigest(),
        "records": records,
        "limits": [
            "Shape/MAC scope only; no numerical activation or gate measurement",
            "Decoder optimization and last-projection policies have different coverage",
            "MAC fractions do not determine energy or speed",
            "Projection eligibility requires checking actual installed module operations and gating",
            "No whole-generator approximation or precision selection was executed",
        ],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
