"""Audit preserved network metrics, W8 preparation, traces and conditional costs.

No producer policy or wrapper is imported. This replays artifact invariants and
checkpoint weight quantization; it does not reconstruct every native activation
or independently rerun the model. Source-budget correctness also relies on the
separate exact-code/impulse tests. Traffic ledgers are explicit alternatives.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from array_evidence_audit import array_identity, digest
from experiment_evidence import local_checkpoint, save_report, source_provenance
from spatial_order_audit import verify as verify_order
from spatial_joint_audit import verify as verify_joint


ROOT = Path(__file__).resolve().parents[1]


def open_arrays(path, expected):
    path = path.resolve()
    path.relative_to(ROOT)
    if digest(path) != expected:
        raise ValueError("retained array digest changed")
    return np.load(path, allow_pickle=False)


def round_even(values):
    lower = np.floor(values)
    fraction = values - lower
    return lower + ((fraction > 0.5) | ((fraction == 0.5) & (lower % 2 == 1)))


def check_weights(campaign, report, checkpoint):
    descriptor = report["weights"]
    checked = 0
    with open_arrays(
        campaign / descriptor["arrays"], descriptor["arrays_sha256"]
    ) as data:
        for name, row in descriptor["layers"].items():
            weight = checkpoint.get_tensor(name + ".weight").float().numpy()
            assert array_identity(weight) == row["original_identity"]
            n, k = weight.shape
            grouped = np.pad(weight, ((0, 0), (0, (-k) % 256))).reshape(n, -1, 256)
            exact = np.max(np.abs(grouped.astype(np.float64)), axis=-1) / 127
            step = np.maximum(exact.astype(np.float32), np.finfo(np.float32).tiny)
            step = np.where(
                step.astype(np.float64) < exact,
                np.nextafter(step, np.float32(np.inf)),
                step,
            )
            normalized = np.divide(grouped, step[..., None], dtype=np.float32)
            codes = round_even(normalized).astype(np.int8)
            np.testing.assert_array_equal(step, data[name + ".steps"])
            np.testing.assert_array_equal(codes, data[name + ".codes"])
            restored = (
                (codes.astype(np.float32) * step[..., None])
                .reshape(n, -1)[:, :k]
                .copy()
            )
            assert array_identity(codes) == row["codes_identity"]
            assert array_identity(step) == row["steps_identity"]
            assert array_identity(restored) == row["reconstructed_identity"]
            checked += codes.size
    return checked


def verify_call(call, data, case, size):
    h, w, k, n = call["shape"]
    rows, group_count, padded_n = h * w, (k + 255) // 256, ((n + 127) // 128) * 128
    widths = data[call["trace_prefix"] + "-widths"]
    tiled = widths.ndim == 2
    if tiled:
        tiles = (h // size) * (w // size)
        assert widths.shape == (tiles, size * size)
        edges = rows - tiles * size * size
        kept = np.count_nonzero(widths) + edges
        edge_bits = 32 if case == "basis-raw" else 8
        code_bits = (int(widths.sum()) + edges * edge_bits) * k
    else:
        assert widths.shape == (rows,)
        edges, kept, code_bits = rows, rows, int(widths.sum()) * k
    counted_bits = (0, 4, 6, 8, 32)
    if case in ("pot5", "pot7"):
        assert not tiled and np.all(widths == int(case[-1]))
        counted_bits = sorted({*counted_bits, int(case[-1])})
    assert set(np.unique(widths)) <= set(counted_bits)
    assert call["dense_rows"] == rows and call["retained_rows"] == kept
    assert call["direct_edge_rows"] == edges
    assert call["logical_code_bytes"] == (code_bits + 7) // 8
    assert call["dense_mathematical_macs"] == rows * k * n
    assert call["retained_mathematical_macs"] == kept * k * n
    assert call["dense_k256_n128_products"] == rows * group_count * 256 * padded_n
    assert call["retained_k256_n128_products"] == kept * group_count * 256 * padded_n
    assert call["valid_final_fp32_bytes"] == rows * n * 4
    scale_bytes = 0 if case in ("weights8", "basis-raw") else kept * group_count * 2
    mode_bytes = (
        (widths.size * 2 + 7) // 8
        if case.startswith("auto-t") or "energy-t" in case
        else 0
    )
    assert call["hypothetical_scale_bytes_int16"] == scale_bytes
    assert call["hypothetical_mode_bytes"] == mode_bytes
    assert call["width_counts"] == {
        str(b): int(np.count_nonzero(widths == b)) for b in counted_bits
    }
    active_inverse = bool(call["inverse_transform_adds"])
    source_adds = (
        sum(
            2 * (size >> level) ** 2 * k * (h // size) * (w // size)
            for level in range(size.bit_length() - 1)
        )
        if active_inverse
        else 0
    )
    assert call["source_transform_adds"] == source_adds
    assert call["inverse_transform_adds"] == (
        source_adds // k * n if source_adds else 0
    )
    certificates = 0
    if "energy-t" in case and widths.size:
        prefix = call["trace_prefix"]
        lower = data[prefix + "-lower_coefficient_norm"]
        upper = data[prefix + "-upper_coefficient_error"]
        unit = data[prefix + "-energy_unit_exponent"]
        assert lower.dtype == upper.dtype == np.uint64
        assert lower.shape == upper.shape == unit.shape == (len(widths),)
        assert np.all(upper <= lower >> int(case.rsplit("t", 1)[1]))
        expected_squares = 3 * len(widths) * size * size * group_count * 256
        assert call["integer_square_values"] == expected_squares
        certificates = len(widths)
    if case.startswith("auto-t") and widths.size:
        prefix = call["trace_prefix"]
        amplitude = data[prefix + "-input_amplitude"]
        bound = data[prefix + "-real_inverse_error_bound"]
        assert np.all(
            bound <= np.ldexp(amplitude, -int(case[6:]))[:, None, None] * (1 + 1e-14)
        )
        certificates = len(widths)
    # Full N128 port words, not only valid tail channels. Physical SRAM byte
    # counts assume a read and a write at every nonterminal K boundary.
    dense_final, retained_final = rows * padded_n * 4, int(kept) * padded_n * 4
    dense_feedback = (2 * group_count - 1) * dense_final
    fused = 2 * (group_count - 1) * retained_final + dense_final
    materialized = (
        2 * group_count * retained_final + dense_final if active_inverse else fused
    )

    def aligned_row_bytes(bits):
        return (((int(bits) * k + 7) // 8 + 63) // 64) * 64

    if tiled:
        aligned_codes = sum(
            aligned_row_bytes(bit) for bit in widths.ravel() if bit
        ) + edges * aligned_row_bytes(edge_bits)
    else:
        aligned_codes = rows * aligned_row_bytes(widths[0])
    # Linear controls use arbitrary FP32 steps. The producer's explicitly
    # hypothetical int16-scale counter is not a storage-equivalent format.
    step_bytes = 4 if case.startswith("linear") or case == "fixed84-linear" else 2
    compatible_scale_bytes = (
        0 if case in ("weights8", "basis-raw") else int(kept) * group_count * step_bytes
    )
    if "source_scale_storage_bytes" in call:
        assert call["source_scale_storage_bytes"] == compatible_scale_bytes
    return certificates, dict(
        dense_rows=rows,
        retained_rows=int(kept),
        k_groups=group_count,
        valid_n=n,
        padded_n=padded_n,
        dense_sram_mediated_bytes=dense_feedback,
        fused_inverse_sram_mediated_bytes=fused,
        materialized_inverse_sram_mediated_bytes=materialized,
        pe_local_k_dense_final_bytes=dense_final,
        pe_local_k_fused_dense_final_bytes=dense_final,
        inverse_staging_vector_bytes=retained_final if active_inverse else 0,
        code_bytes=call["logical_code_bytes"],
        metadata_bytes=compatible_scale_bytes + int(mode_bytes),
        counterfactual_int16_scale_bytes=int(scale_bytes),
        compatible_scale_bytes=compatible_scale_bytes,
        per_row_code_aligned64_bytes=aligned_codes,
        raw_tile_bytes=call["buffered_raw_tile_bytes"],
        observer_tile_bytes=call.get("hypothetical_observer_tile_bytes", 0),
    )


def verify_integer_inventory(call, data, case, size, folded):
    """Independent cell counts; no compiler, selector or receiver imports."""
    _, _, k, n = call["shape"]
    padded_n = ((n + 127) // 128) * 128
    assert (
        call["reference_integer_dots"]
        == call["retained_rows"] * ((k + 255) // 256) * padded_n
    )
    adds = halves = 0
    if case.startswith("energy-t"):
        widths = data[call["trace_prefix"] + "-widths"]
        assert np.all(widths[:, 0] == 8)
        for level in range(1, size.bit_length()):
            half = (1 << level) // 2
            for i in range(half):
                for j in range(half):
                    children = [
                        i * size + j + half,
                        (i + half) * size + j,
                        (i + half) * size + j + half,
                    ]
                    active = (widths[:, children] > 0).sum(axis=1)
                    adds += int(np.array([0, 2, 6, 8])[active].sum())
                    halves += int(np.array([1, 2, 4, 4])[active].sum())
    assert call["compiled_inverse_adds"] == adds * n
    assert call["compiled_inverse_halves"] == (0 if folded else halves * n)


def audit(campaign):
    report_path = campaign / "report.json"
    report = json.loads(report_path.read_text())
    assert report["status"] == "complete" and report["native_after_matches_bytes"]
    count = len(report["dataset"]["manifest"])
    labels = np.array([row["target"] for row in report["dataset"]["manifest"]])
    checkpoint_dir = local_checkpoint(
        report["checkpoint"]["repository"], report["checkpoint"]["revision"]
    )
    assert (
        digest(checkpoint_dir / "model.safetensors")
        == report["checkpoint"]["files_sha256"]["model.safetensors"]
    )
    with safe_open(
        checkpoint_dir / "model.safetensors", framework="pt", device="cpu"
    ) as checkpoint:
        weight_codes = check_weights(campaign, report, checkpoint)
        events = report["geometry"]["events"]
        macs = 0
        expected_shapes = {}
        for event in events:
            weight = checkpoint.get_tensor(event["layer"] + ".weight")
            expected = int(np.prod(event["output_shape"])) * int(
                np.prod(weight.shape[1:])
            )
            assert expected == event["mathematical_macs"]
            macs += expected
            if event["layer"] in report["settings"]["selected_layers"]:
                expected_shapes[event["layer"]] = event["input_shape"][1:] + [
                    event["output_shape"][-1]
                ]
    assert macs == report["geometry"]["matrix_convolution_macs"]
    native_case = next(row for row in report["cases"] if row["case"] == "native")
    with open_arrays(
        ROOT / native_case["arrays"], native_case["arrays_sha256"]
    ) as data:
        native = data["logits"]
    results, call_count, certificates, admission_tiles, joint_tiles = [], 0, 0, 0, 0
    for row in report["cases"]:
        assert row["status"] == "complete"
        ledger, coverage = [], set()
        with open_arrays(ROOT / row["arrays"], row["arrays_sha256"]) as data:
            values = data["logits"]
            assert (
                values.shape == native.shape == (count, 1000)
                and np.isfinite(values).all()
            )
            np.testing.assert_array_equal(data["labels"], labels)
            assert array_identity(values) == row["logits_identity"]
            prediction = np.argmax(values, axis=1)
            assert (
                int(np.count_nonzero(prediction == labels))
                == row["metrics"]["top1_correct"]
            )
            assert prediction.tolist() == row["metrics"]["predictions"]
            assert (
                int(np.count_nonzero(prediction == native.argmax(axis=1)))
                == row["metrics"]["top1_reference_agreement"]
            )
            delta = values.astype(np.float64) - native
            assert np.isclose(
                np.sqrt(np.square(delta).mean()),
                row["metrics"]["logit_rmse"],
                rtol=1e-14,
                atol=1e-16,
            )
            relative = np.sqrt(
                np.square(delta).sum() / np.square(native.astype(np.float64)).sum()
            )
            assert np.isclose(
                relative, row["metrics"]["logit_relative_l2"], rtol=1e-14, atol=1e-16
            )
            for call in row["calls"]:
                key = (call["input_index"], call["layer"])
                assert key not in coverage and 0 <= key[0] < count
                coverage.add(key)
                assert call["shape"] == expected_shapes[call["layer"]]
                checked, costs = verify_call(
                    call, data, row["case"], report["settings"]["tile_size"]
                )
                joint_tiles += verify_joint(
                    call, data, row["case"], report["settings"]["tile_size"]
                )
                admission_tiles += (
                    0
                    if call.get("source_allocator") == "joint"
                    else verify_order(
                        call,
                        data,
                        row["case"],
                        report["settings"]["tile_size"],
                        report["settings"].get("drop_order", "fixed"),
                    )
                )
                if report["settings"].get("product_oracle") == "cpu-int8":
                    verify_integer_inventory(
                        call,
                        data,
                        row["case"],
                        report["settings"]["tile_size"],
                        report["settings"]["fold_inverse_normalization"],
                    )
                certificates += checked
                ledger.append(costs)
                call_count += 1
        assert len(coverage) == (
            0 if row["case"] == "native" else count * len(expected_shapes)
        )
        for key, value in row["totals"].items():
            assert value == sum(call[key] for call in row["calls"])
        skipped = sum(
            call["dense_mathematical_macs"] - call["retained_mathematical_macs"]
            for call in row["calls"]
        ) / (count * macs)
        assert skipped == row["whole_model_mathematical_mac_skip_fraction"]
        aggregate = {
            key: sum(cost[key] for cost in ledger)
            for key in (
                "dense_sram_mediated_bytes",
                "fused_inverse_sram_mediated_bytes",
                "materialized_inverse_sram_mediated_bytes",
                "pe_local_k_dense_final_bytes",
                "pe_local_k_fused_dense_final_bytes",
                "inverse_staging_vector_bytes",
                "code_bytes",
                "metadata_bytes",
                "per_row_code_aligned64_bytes",
            )
        }
        results.append(
            dict(
                case=row["case"],
                metrics=row["metrics"],
                whole_model_mathematical_mac_skip_fraction=skipped,
                traffic=aggregate,
                per_call=ledger,
            )
        )
    return dict(
        campaign=campaign.name,
        report_sha256=digest(report_path),
        inputs=count,
        manifest_hashes=[row["sha256"] for row in report["dataset"]["manifest"]],
        checked_weight_codes=weight_codes,
        checked_calls=call_count,
        checked_certificate_records=certificates,
        checked_admission_tiles=admission_tiles,
        checked_joint_tiles=joint_tiles,
        checked_integer_inventory_calls=(
            call_count if report["settings"].get("product_oracle") == "cpu-int8" else 0
        ),
        cases=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_order_audit.py",
            "spatial_joint_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    reports = [audit(path.resolve()) for path in args.campaign]
    overlaps = [
        dict(
            first=a["campaign"],
            second=b["campaign"],
            shared_input_hashes=len(
                set(a["manifest_hashes"]) & set(b["manifest_hashes"])
            ),
        )
        for i, a in enumerate(reports)
        for b in reports[i + 1 :]
    ]
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            campaigns=reports,
            input_overlaps=overlaps,
            limitations=[
                "Artifact/weight/metric/count audit, not a second independent full-model inference",
                "Saved certificate inequalities do not reconstruct the hidden native activations; exact-code and inverse tests establish their algorithmic scope",
                "Conditional full-N128 SRAM/PE-local traffic alternatives are not measured hardware accesses or joules",
                "Row-aligned code bursts exclude separate metadata transfers, read caches and address lookup; continuous packing is another baseline",
                "No RTL, sustained rate, target bank mapping, nonlinear full-network certificate or novelty proof",
            ]
        ),
    )
    print(
        sum(r["checked_calls"] for r in reports),
        "calls audited; overlaps",
        overlaps,
        flush=True,
    )


if __name__ == "__main__":
    main()
