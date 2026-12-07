"""Typed stage demand from completed dense F2 control evidence.

Counts describe the declared direct-transform/early-inverse software contract.
Conditional single-issue demand is not target cycles, energy, or a scheduler.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

from experiment_evidence import save_report, source_provenance
from array_evidence_audit import digest

ROOT = Path(__file__).resolve().parents[1]
NORMALIZED = {"normalized8", "normalized9-s4", "normalized9-s8"}


def layer_counts(layer):
    batch, channels, height, width = layer["input_shape"]
    out_batch, outputs, out_h, out_w = layer["output_shape"]
    assert batch == out_batch == 1 and (height, width) == (out_h, out_w)
    assert min(channels, outputs, height, width) > 0
    assert channels % 256 == outputs % 128 == height % 4 == width % 4 == 0
    groups, panels = channels // 256, outputs // 128
    windows = (height // 2) * (width // 2)
    contexts = 16 * windows * groups * panels
    values = 16 * windows * channels
    work = layer["work"]
    assert work["merged_coordinate_vectors"] == work["issued_vectors"] == contexts
    assert work["low_vectors"] == contexts and work["high_vectors"] == 0
    assert work["actual_zero_product_rows"] == work["actual_two_product_rows"] == 0
    inverse = (28 * groups - 4) * windows * outputs
    if "scalar_inverse_additions" in work:
        assert work["scalar_inverse_additions"] == inverse
    if "current_range_values" in work:
        assert work["current_range_values"] == values
    normalized = layer["source_mode"] in NORMALIZED
    products = work.get("fp32_normalization_products", 0)
    assert products == (values if normalized else 0)
    return dict(
        array_vectors=contexts,
        source_values_once=values,
        direct_input_fp32_adds=3 * values,
        # Separable retention is an additional buffer/traffic control, not free.
        retained_separable_input_fp32_adds=2 * values,
        output_source_scale_fp32_products=128 * contexts,
        output_weight_scale_fp32_products=128 * contexts,
        inverse_and_k_fp32_adds=inverse,
        recorded_normalization_fp32_products=products,
        recorded_integer_queries=work.get("integer_query_values", 0),
        legacy_encoding_value_visits_unpriced=(
            0 if normalized else work.get("actual_encoding_values", values * panels)
        ),
        sparse_128_component_steps=work.get("padded_vector_correction_steps", 0),
        offset_128_component_vectors=work.get(
            "offset_correction_vectors", work.get("correction_vectors", 0)
        ),
        sparse_w_row_payload_bytes=work.get("rhs_row_read_bytes", 0),
        fp32_array_output_interface_bytes=512 * contexts,
    )


def conditional_rates(total):
    vectors = total["array_vectors"]
    base = sum(
        total[key]
        for key in (
            "direct_input_fp32_adds",
            "output_source_scale_fp32_products",
            "output_weight_scale_fp32_products",
            "inverse_and_k_fp32_adds",
            "recorded_normalization_fp32_products",
        )
    )
    retained = base - total["source_values_once"]
    repairs = (
        total["sparse_128_component_steps"] + total["offset_128_component_vectors"]
    )
    return dict(
        source_values_per_array_vector=total["source_values_once"] / vectors,
        inverse_fp32_adds_per_array_vector=total["inverse_and_k_fp32_adds"] / vectors,
        sparse_steps_per_array_vector=total["sparse_128_component_steps"] / vectors,
        offset_vectors_per_array_vector=total["offset_128_component_vectors"] / vectors,
        unfused_common_128_lane_issue_demand=(base / 128 + repairs) / vectors,
        retained_input_common_128_lane_issue_demand=(retained / 128 + repairs)
        / vectors,
        omitted_legacy_encoding_values_per_array_vector=total[
            "legacy_encoding_value_visits_unpriced"
        ]
        / vectors,
    )


def verify_historical_sources(report):
    revision = report["experiments"]["commit"]
    assert report["experiments"]["dirty"] is False
    for name, sha in report["source_sha256"].items():
        assert Path(name).name == name and name.endswith(".py")
        data = subprocess.check_output(
            ["git", "cat-file", "blob", f"{revision}:scripts/{name}"], cwd=ROOT
        )
        assert hashlib.sha256(data).hexdigest() == sha, name
    return revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    records = []
    for path in args.source:
        source = json.loads(path.read_text())
        assert source["status"] == "complete"
        revision = verify_historical_sources(source)
        cases = []
        for case in source["cases"]:
            if case["mode"] == "original":
                continue
            total = Counter()
            layers = []
            for layer in case["layers"]:
                counts = layer_counts(layer)
                total.update(counts)
                layers.append(
                    dict(
                        layer=layer["layer"],
                        counts=counts,
                        rates=conditional_rates(counts),
                    )
                )
            cases.append(
                dict(
                    mode=case["mode"],
                    quality=case["quality"],
                    counts=dict(total),
                    rates=conditional_rates(total),
                    layers=layers,
                )
            )
        records.append(
            dict(
                source=str(path.resolve().relative_to(ROOT)),
                sha256=digest(path),
                executed_source=revision,
                cases=cases,
            )
        )
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    save_report(
        output / "report.json",
        dict(
            status="complete",
            **provenance,
            records=records,
            limitations=[
                "Saved count/geometry and historical Git-source checks only, not a new neural forward or independent source/receiving reconstruction.",
                "Admits full K256/N128 dense ordinary convolutions with all coordinate rows live; rejects skipped/tail cases instead of silently padding.",
                "Current direct input graph uses three adds per coefficient. The two-add retained-separable control needs intermediate state/ports and numerical compatibility.",
                "Issue demand assumes ONE shared 128-lane single-issue unit, unfused FP32 adds/products and one instruction per signed sparse or fused offset vector. Dedicated pipelines or fusion change this hypothesis.",
                "Legacy source encoding, new integer queries/carrier conversion, range observation, reciprocals, bias/nonlinearity, ports, loading, overlap and clock costs remain additional/unpriced.",
                "No target lane count, throughput, hardware energy or standalone novelty is established. Array output bytes are interface demand, not actual RESULT SRAM writes.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
