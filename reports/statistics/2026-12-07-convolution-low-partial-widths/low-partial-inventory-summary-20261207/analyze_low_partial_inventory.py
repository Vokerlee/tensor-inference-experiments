"""Saved-width statistics and receiver-replay audit; no model/quantizer rerun."""

import argparse
import json
from pathlib import Path

from analyze_common_k_factors import analyze, digest


def summarize(root, source):
    report = json.loads(source.read_text())
    factors = analyze(root, source)
    assert report["low_inventory_enabled"]
    parent_path = root / report["receiver_control"]["path"]
    assert digest(parent_path) == report["receiver_control"]["sha256"]
    prior = json.loads(parent_path.read_text())
    lookup = {(op["capture"], op["layer"]): op for op in prior["operators"]}
    for op in report["operators"]:
        previous = lookup[op["capture"], op["layer"]]
        for case, control in zip(op["cases"], previous["cases"], strict=True):
            assert case["case"] == control["case"]
            assert case["prior_receiver_bits_work_and_metrics_verified"]
            for key in ("output_identity", "work", "metrics", "source"):
                assert case[key] == control[key]
            s = case["low_integer_inventory"]
            assert (
                s["source_rows"]
                == s["raw_frame_vectors"]
                == case["work"]["low_array_vectors"]
            )
            assert s["zero_source_rows"] == s["raw_zero_frame_vectors"] == 0
            assert (
                s["valid_integer_values"]
                == s["padded_integer_values"]
                == s["raw_frame_vectors"] * 128
            )
            assert (
                s["fixed_fp32_interface_capacity_bytes"] == s["raw_frame_vectors"] * 512
            )
            assert sum(s["raw_frame_signed_width_histogram"]) == s["raw_frame_vectors"]
            assert (
                sum(s["raw_frame_signed_width_histogram"][:17])
                == s["raw_int16_frame_vectors"]
            )
            assert (
                sum(s["raw_frame_signed_width_histogram"][:25])
                == s["raw_int24_frame_vectors"]
            )
            assert (
                s["raw_frame_signed_width_histogram"]
                == s["normalized_frame_signed_width_histogram"]
            )
            assert s["nonzero_source_common_power2_histogram"][0] == s["source_rows"]
            assert sum(s["nonzero_source_common_power2_histogram"][1:]) == 0
    rows = []
    for index, name in enumerate(c["case"] for c in report["operators"][0]["cases"]):
        samples = [
            op["cases"][index]["low_integer_inventory"] for op in report["operators"]
        ]
        counts = {
            key: sum(s[key] for s in samples)
            for key, value in samples[0].items()
            if isinstance(value, int)
        }
        hist = [
            sum(s["raw_frame_signed_width_histogram"][bit] for s in samples)
            for bit in range(33)
        ]
        vectors = counts["raw_frame_vectors"]
        fixed24 = vectors * 384
        fixed32 = vectors * 512
        assert counts["raw_int24_frame_vectors"] == vectors
        payload = (
            counts["raw_int16_frame_vectors"] * 256
            + (vectors - counts["raw_int16_frame_vectors"]) * 384
        )
        assert payload == counts["raw_hypothetical_frame_payload_bytes"]
        tagged = payload + vectors
        aligned = (
            counts["raw_int16_frame_vectors"] * 320
            + (vectors - counts["raw_int16_frame_vectors"]) * 448
        )
        assert aligned == counts["raw_hypothetical_64byte_aligned_with_mode_bytes"]
        row = dict(
            case=name,
            counts=counts,
            raw_signed_width_histogram=hist,
            fraction_int16=counts["raw_int16_frame_vectors"] / vectors,
            minimum_signed_width=min(i for i, v in enumerate(hist) if v),
            maximum_signed_width=max(i for i, v in enumerate(hist) if v),
            fixed24_payload_bytes=fixed24,
            fixed32_payload_bytes=fixed32,
            adaptive16_24_tagged_logical_bytes=tagged,
            adaptive16_24_logical_saving_vs_fixed24=1 - tagged / fixed24,
            adaptive16_24_aligned_saving_vs_fixed24=1 - aligned / fixed24,
            sample_only_fixed20_payload_bytes=vectors * 320,
            scalar_work_and_quality=factors["cases"][index],
        )
        rows.append(row)
    return dict(
        status="complete",
        source_report=str(source.relative_to(root)),
        source_report_sha256=digest(source),
        verified_source_commit=factors["verified_source_commit"],
        source_git_blobs_verified=factors["source_git_blobs_verified"],
        receiver_output_words_reverified=12 * 8 * 16 * 512 * 16,
        per_control_vectors=98304,
        controls=8,
        operator_cases=12,
        maximum_probe_rss_kib=report["maximum_rss_kib"],
        cases=rows,
        limitations=[
            "Saved-statistics audit verifies historical source/input hashes and matching prior receiving outputs/work/metrics; it does not independently execute the receiver.",
            "Eight controls reuse the same twelve frozen operator cases and some identical LOW products; they are not independent samples/networks.",
            "Widths describe raw signed8 LOW products before HIGH, affine offsets, source/W scales and inverse/K operations. They cannot be applied to FP32 feedback without an arithmetic/storage contract.",
            "Fixed24 is a strong payload control for the bounded K256 signed8 dot; scalar scales/context, physical allocation/ports and codec service are extra.",
            "One-byte per-row tag and64-byte independent row alignment are explicit hypothetical layouts, not measured target transactions. Fixed20 only fits this sample and requires overflow handling for future values.",
            "The fixed512-byte FP32 output port remains unchanged. No target energy/cycles, full-model quality or new codec principle demonstrated.",
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repository", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    r = summarize(args.repository.resolve(), args.source.resolve())
    r["analysis_sha256"] = digest(Path(__file__))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(
        json.dumps(r, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                key: r[key]
                for key in (
                    "status",
                    "source_git_blobs_verified",
                    "receiver_output_words_reverified",
                    "maximum_probe_rss_kib",
                )
            }
        )
    )
    for row in r["cases"]:
        print(
            json.dumps(
                {
                    key: row[key]
                    for key in (
                        "case",
                        "fraction_int16",
                        "adaptive16_24_logical_saving_vs_fixed24",
                        "adaptive16_24_aligned_saving_vs_fixed24",
                    )
                }
            )
        )


if __name__ == "__main__":
    main()
