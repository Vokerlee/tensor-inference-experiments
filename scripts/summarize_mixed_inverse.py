"""Audit matched arithmetic/packed state and compare stronger storage controls.

Recorded identities/accounting only, not independent full numerical replay.
Unit tests provide the independent matrix/FP32 graph and byte-boundary checks.
"""

import argparse
import json
from math import sqrt
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


def audit_panel(integer, mixed):
    g, m, n = integer["groups"], integer["windows"], integer["outputs"]
    assert mixed["integer_additions"] == 16 * g * m * n
    assert mixed["fp32_additions"] == (12 * g - 4) * m * n
    assert mixed["converted_values"] == 8 * g * m * n
    assert integer["converted_values"] == 4 * g * m * n
    assert integer["integer_additions"] == 24 * g * m * n
    assert integer["fp32_additions"] == 4 * (g - 1) * m * n
    assert (
        mixed["integer_additions"] + mixed["fp32_additions"]
        == integer["integer_additions"] + integer["fp32_additions"]
    )
    assert mixed["early_converted_values"] == 16 * g * m * n
    assert mixed["state"]["integer_partial_bytes"] == 2 * m * n * 4
    assert mixed["state"]["fp32_ordered_sum_bytes"] == 4 * m * n * 4


def summarize(dense, packed, forwarded):
    for r in (dense, packed, forwarded):
        assert r["status"] == "complete" and len(r["operators"]) == 48
        assert r["parent_sha256"] == dense["parent_sha256"]
    scores = {
        name: dict(
            sse=0.0,
            energy=0.0,
            arithmetic_sse=0.0,
            bf16_words_changed=0,
            fp32_words_changed=0,
        )
        for name in ("integer", "mixed", "early")
    }
    traffic = dict(
        reads=0,
        writes=0,
        packet_bytes=0,
        fixed32_payload_bytes=0,
        zero_gated32_payload_bytes=0,
        zero_gated24_fallback32_payload_bytes=0,
        adaptive_payload_bytes=0,
        packet_header_bytes=0,
        offset_table_bytes_summed=0,
    )
    totals = dict(integer_converted=0, mixed_converted=0, early_converted=0)
    ratios = []
    for a, b, c in zip(
        dense["operators"], packed["operators"], forwarded["operators"], strict=True
    ):
        assert a["controls"] == b["controls"] == c["controls"]
        for key in (
            "capture",
            "layer",
            "source_arrays_sha256",
            "weight_fp32_sha256",
            "bias_fp32_sha256",
        ):
            assert a[key] == b[key] == c[key]
        for name, value in c["controls"].items():
            s = scores[name]
            s["sse"] += value["metrics"]["sum_squared_error"]
            s["energy"] += value["metrics"]["reference_squared_energy"]
            s["arithmetic_sse"] += value["receiving_arithmetic_vs_integer"][
                "sum_squared_error"
            ]
            s["bf16_words_changed"] += value["bf16_words_different_from_integer"]
            s["fp32_words_changed"] += value["fp32_words_different_from_integer"]
        for integer, mixed, store in zip(
            c["panels"], c["mixed_panels"], c["packed_panels"], strict=True
        ):
            audit_panel(integer, mixed)
            assert store["all_outputs_exact_dense_mixed"]
            g, m, n = integer["groups"], integer["windows"], integer["outputs"]
            values = store["storage"]
            assert values["writes"] == values["reads"] == 20 * g * m
            counts = [
                a + b
                for a, b in zip(
                    values["read_modes"], values["write_modes"], strict=True
                )
            ]
            accesses = sum(counts)
            assert accesses == values["writes"] + values["reads"]
            payload = n * (2 * counts[1] + 3 * counts[2] + 4 * counts[3])
            assert (
                payload + 2 * accesses
                == values["packet_read_bytes"] + values["packet_write_bytes"]
            )
            assert values["offset_table_bytes"] == 8 * m
            traffic["reads"] += values["reads"]
            traffic["writes"] += values["writes"]
            traffic["packet_bytes"] += payload + 2 * accesses
            traffic["fixed32_payload_bytes"] += 4 * n * accesses
            traffic["zero_gated32_payload_bytes"] += 4 * n * sum(counts[1:])
            traffic["zero_gated24_fallback32_payload_bytes"] += n * (
                3 * (counts[1] + counts[2]) + 4 * counts[3]
            )
            traffic["adaptive_payload_bytes"] += payload
            traffic["packet_header_bytes"] += 2 * accesses
            traffic["offset_table_bytes_summed"] += 8 * m
            totals["integer_converted"] += integer["converted_values"]
            totals["mixed_converted"] += mixed["converted_values"]
            totals["early_converted"] += mixed["early_converted_values"]
            ratios.append(
                (store["fp32_state_bytes"] + values["peak_logical_bytes"])
                / (6 * m * n * 4)
            )
    for value in scores.values():
        value["relative_l2"] = sqrt(value["sse"] / value["energy"])
        value["receiving_arithmetic_l2_over_original_reference"] = sqrt(
            value["arithmetic_sse"] / value["energy"]
        )
    traffic["adaptive_payload_reduction_vs_zero_gated32"] = (
        1 - traffic["adaptive_payload_bytes"] / traffic["zero_gated32_payload_bytes"]
    )
    traffic["adaptive_payload_reduction_vs_zero_gated24_fallback32"] = (
        1
        - traffic["adaptive_payload_bytes"]
        / traffic["zero_gated24_fallback32_payload_bytes"]
    )
    return dict(
        operators=48,
        outputs=sum(o["output_values"] for o in dense["operators"]),
        scores=scores,
        traffic=traffic,
        conversions=totals,
        per_panel_logical_state_peak_ratio_to_dense_six_planes=dict(
            minimum=min(ratios), maximum=max(ratios)
        ),
        all_three_campaign_controls_exact=True,
    )


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dense", "packed", "forwarded", "banks", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    source = source_provenance(
        root, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")
    )
    reports = {
        name: json.loads(getattr(a, name).read_text())
        for name in ("dense", "packed", "forwarded", "banks")
    }
    assert (
        reports["banks"]["status"] == "complete"
        and len(reports["banks"]["records"]) == 144
    )
    summary = summarize(*(reports[name] for name in ("dense", "packed", "forwarded")))
    a.output.resolve().relative_to(root / "results")
    a.output.parent.mkdir(parents=True, exist_ok=False)
    save_report(
        a.output,
        dict(
            status="complete",
            **source,
            scope=__doc__,
            parents={name: digest(getattr(a, name)) for name in reports},
            **summary,
            limitations=[
                "Additional receiving arithmetic is measured against the fixed integer control on frozen operands, not a complete changed decoder.",
                "Payload counts exclude codec, allocator, metadata/index accesses and banking. Zero-gated fixed24 with32 fallback is a stronger comparator, not an already implemented alternative storage backend.",
                "State ratios are individual-panel logical peaks, not simultaneous whole-network memory or a physically bounded arena.",
                "Fixed512-byte vector-aligned storage can erase all nonzero16/24 payload-transfer savings; shared row addressing can add bank issue groups.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
