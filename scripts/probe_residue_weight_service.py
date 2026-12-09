"""Probe exact service primitives and price their explicit ALU graph.

Existing archived admission masks instantiate the cost ledger. No model is
loaded or executed; capacity ratios are not accelerator timings or energy.
"""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from residue_weight_service import (
    Operations, compact_weights, delay_output_modulo, expand_weights,
    fold_interval, folded_modulo, input_line, separable,
)
from residue_winograd_range import A, B, H, MODULI, centered


ROOT = Path(__file__).resolve().parents[1]


def primitive_cases():
    rng = np.random.default_rng(2026120921)
    weights = rng.integers(-127, 128, (2, 8, 3, 3), dtype=np.int8)
    source = rng.integers(-127, 128, (2, 8, 6, 6), dtype=np.int8)
    arrays = dict(weights=weights, source=source)
    rows = []
    source_ops = Operations()
    arrays["input_transformed"] = separable(source, input_line, source_ops)
    np.testing.assert_array_equal(arrays["input_transformed"], B @ source.astype(np.int64) @ B.T)
    for modulus in MODULI:
        weight_ops = Operations()
        compact = compact_weights(weights, modulus)
        expanded = expand_weights(compact, modulus, weight_ops)
        expected = centered((H @ weights.astype(np.int64) @ H.T) * pow(576, -1, modulus), modulus)
        np.testing.assert_array_equal(expanded, expected)
        arrays[f"compact_{modulus}"] = compact
        arrays[f"expanded_{modulus}"] = expanded
        products = rng.integers(-256 * 126**2, 256 * 126**2 + 1, (4, 6, 6), dtype=np.int64)
        inverse_ops = Operations()
        actual = delay_output_modulo(products, modulus, inverse_ops)
        np.testing.assert_array_equal(actual, centered(A @ (products % modulus) @ A.T, modulus))
        arrays[f"products_{modulus}"] = products
        arrays[f"inverse_{modulus}"] = actual
        values = np.concatenate((np.array([-2**31, -1, 0, 1, 2**31 - 1]),
                                 rng.integers(-2**31, 2**31, 256, dtype=np.int64)))
        folded, stages = folded_modulo(values, modulus)
        np.testing.assert_array_equal(folded, centered(values, modulus))
        arrays[f"fold_inputs_{modulus}"] = values
        arrays[f"fold_stages_{modulus}"] = np.stack(stages)
        arrays[f"fold_outputs_{modulus}"] = folded
        ranges = [(-2**31, 2**31 - 1)]
        for _ in range(8):
            ranges.append(fold_interval(*ranges[-1], modulus))
        assert 0 <= ranges[-1][0] <= ranges[-1][1] < 2 * modulus
        rows.append(dict(modulus=modulus, compact_bytes=compact.nbytes,
                         expanded_bytes=expanded.nbytes, weight_operations=dict(weight_ops.counts),
                         inverse_operations=dict(inverse_ops.counts),
                         weight_intermediate_maximum=weight_ops.absolute_maximum,
                         inverse_intermediate_maximum=inverse_ops.absolute_maximum,
                         full_int32_fold_ranges=ranges))
    return arrays, dict(source_operations=dict(source_ops.counts), cases=rows,
                        exact_bound=dict(raw_plane=256 * 126**2,
                                         inverse=256 * 126**2 * 19**2,
                                         fp32_exact_prefix_limit=2**24, int32_limit=2**31))


def admission_costs():
    directory = ROOT / "reports/statistics/2026-12-09-residue-winograd-range"
    manifest = json.loads((directory / "manifest.json").read_text())
    archive_path = directory / manifest["archive"]
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == manifest["archive_sha256"]
    final = manifest["datasets"][-1]
    rows = []
    with ZipFile(archive_path) as archive:
        report = json.loads(archive.read(final + "/report.json"))
        for record in report["operators"]:
            raw = archive.read(final + "/" + record["arrays"])
            assert hashlib.sha256(raw).hexdigest() == record["arrays_sha256"]
            with np.load(BytesIO(raw), allow_pickle=False) as data:
                selected = data["live_interval_vectors"] < data["strong_f2_vectors"]
                counts = data["live_interval_panel_counts"]
                used = selected[None] & (np.arange(4)[:, None, None] < counts)
            channels = record["source_identity"]["shape"][1]
            outputs = record["weight_identity"]["shape"][0]
            columns = np.minimum(128, outputs - np.arange(used.shape[2]) * 128)
            source_regions = int(used.any((0, 2)).sum())
            source_fields = int(used.any(2).sum())
            weight_pairs = int((used.any(1) * columns).sum()) * channels
            output_lanes = int((used * columns).sum())
            row = dict(capture=record["capture"], layer=record["layer"], group=record["group"],
                       channels=channels, outputs=outputs, source_regions=source_regions,
                       source_fields=source_fields, weight_pairs=weight_pairs, output_lanes=output_lanes,
                       source_alu=228 * channels * source_regions,
                       source_modulo=36 * channels * source_fields,
                       inline_weight_alu=144 * weight_pairs,
                       inline_weight_modulo=36 * weight_pairs,
                       inverse_alu=130 * output_lanes,
                       old_plane_modulo=36 * output_lanes,
                       new_output_modulo=16 * output_lanes,
                       output_fp32_to_int32=36 * output_lanes,
                       compact_backing_bytes=9 * weight_pairs,
                       expanded_program_bytes=record["new_residue_weight_program_payload_bytes"],
                       avoided_argument_return_bytes=record["avoided_argument_return_bytes"],
                       hybrid_array_vectors=record["vectors"]["strong_best"])
            rows.append(row)
    numeric = ("source_alu", "source_modulo", "inline_weight_alu", "inline_weight_modulo",
               "inverse_alu", "old_plane_modulo", "new_output_modulo", "output_fp32_to_int32",
               "compact_backing_bytes", "expanded_program_bytes", "avoided_argument_return_bytes",
               "hybrid_array_vectors")
    totals = {name: sum(row[name] for row in rows) for name in numeric}
    rates = []
    for repeated_cohorts in (1, 4, 16, 44):
        # Ideal sharing/overlap: weights prepared once, non-weight work repeats.
        # These are hypothetical repeated workload counts, not new independent
        # input measurements or an executable hardware schedule.
        budget = totals["hybrid_array_vectors"] * repeated_cohorts
        alu = totals["inline_weight_alu"] + repeated_cohorts * (totals["source_alu"] + totals["inverse_alu"])
        modulo = totals["inline_weight_modulo"] + repeated_cohorts * (totals["source_modulo"] + totals["new_output_modulo"])
        rates.append(dict(repeated_cohorts=repeated_cohorts,
                          alu_scalar_per_array_issue=alu / budget,
                          modulo_scalar_per_array_issue=modulo / budget,
                          ideal_128lane_alu_slots_per_issue=alu / (128 * budget),
                          ideal_128lane_modulo_slots_per_issue=modulo / (128 * budget)))
    return dict(parent_archive_sha256=manifest["archive_sha256"], rows=rows, totals=totals, rates=rates,
                limits=["This prices one unfused straight-line graph, not an algorithm-independent lower bound",
                        "minimum source sharing across panels and ideal compute overlap are assumed",
                        "F2 work, packing, conversion, interval selection, CRT and transfers are omitted from rates",
                        "modulo is a separate primitive with no assumed unit latency or throughput",
                        "repeated-cohort ratios do not extend the observed neural population",
                        "smaller backing storage does not change expanded bank programming or core returns"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    arrays, primitives = primitive_cases()
    np.savez_compressed(args.output / "primitives.npz", **arrays)
    report = dict(status="complete", primitives=primitives, admission_costs=admission_costs(),
                  array_sha256=hashlib.sha256((args.output / "primitives.npz").read_bytes()).hexdigest())
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(status="complete", totals=report["admission_costs"]["totals"],
                          rates=report["admission_costs"]["rates"])))


if __name__ == "__main__":
    main()
