"""Model-side projection interventions for paired native LTX step tests.

The fixed mean/full-delta option is the Diff4Diff baseline (Bich et al.,2026,
arXiv2611.36272), adapted to these grids; no new transform is claimed.
Source grids use current K256 row ranges with general FP32 scales, not POT
scales or per-network calibration. Required products execute after encoding;
all metrics and hashes are offline validation, not hardware controller work.
"""

from contextlib import contextmanager
import hashlib
import struct
from types import MethodType

import numpy as np
import torch

from array_evidence_audit import array_identity
from bounded_projection_refinement import weight_bank
from affine_coordinate_sources import encode as encode_coordinates
from affine_projection_work import WorkLedger
from current_mean_correction import SourceMeans, correct, source_means, weight_means
from folded_coordinate_sources import encode as encode_folded_coordinates

MODE_BITS = {
    "w8": None,
    "a8w8": (8, 8),
    "a9w8": (9, 9),
    "a8w8-source-mean": (8, 8),
    "a9w8-source-mean": (9, 9),
    "a8w8-floating-mean": (8, 8),
    "a9w8-floating-mean": (9, 9),
    "d4d-m9d8w8-floating-mean": (9, 8),
    "a8w8-fp32-floating-mean": (8, 8),
    "a9w8-fp32-floating-mean": (9, 9),
    "d4d-m9d8w8-fp32-floating-mean": (9, 8),
    "d4d-w8": None,
    "d4d-a8w8": (8, 8),
    "d4d-a9w8": (9, 9),
    "d4d-m9d8w8": (9, 8),
    "d4d-m8d9w8": (8, 9),
}
MODES = tuple(MODE_BITS)


def metrics(value, reference):
    value = value.detach().float().cpu().numpy()
    reference = reference.detach().float().cpu().numpy()
    error = value.astype(np.float64) - reference.astype(np.float64)
    squared_error = float(np.square(error).sum())
    energy = float(np.square(reference.astype(np.float64)).sum())
    return dict(
        identity=array_identity(value),
        sum_squared_error=squared_error,
        reference_energy=energy,
        relative_l2=float(np.sqrt(squared_error / energy)) if energy else None,
        maximum_absolute_error=float(np.abs(error).max(initial=0)),
        mean_error=float(error.mean()),
        values=int(error.size),
    )


@torch.inference_mode()
def projection(values, weights, bias, *, mode, guidance_scale=3.0):
    if (
        mode not in MODES
        or values.dtype != torch.bfloat16
        or values.ndim != 3
        or values.shape[:2] != (2, 128)
        or values.shape[-1] % 256
        or weights.dtype != torch.bfloat16
        or weights.ndim != 2
        or weights.shape[1] != values.shape[-1]
        or weights.shape[0] % 128
        or bias is None
        or bias.shape != (weights.shape[0],)
        or values.device.type != "cuda"
    ):
        raise ValueError("native BF16 CFG2/M128/K256/N128-aligned projection required")
    native_inputs = values.detach().float().cpu().numpy()
    mean_bypass = mode.endswith("-source-mean")
    folded_bypass = mode.endswith("-floating-mean")
    range_arithmetic = "fp32" if "-fp32-" in mode else "reference"
    observer_work = {}
    transformed = mode.startswith("d4d-")
    quantizer = mode.removeprefix("d4d-")
    if transformed:
        # Diff4Diff Eq.3 uses FULL delta, not a rescaled orthogonal Hadamard.
        inputs = np.stack(
            (
                np.multiply(
                    np.add(native_inputs[1], native_inputs[0], dtype=np.float32),
                    np.float32(0.5),
                    dtype=np.float32,
                ),
                np.subtract(native_inputs[1], native_inputs[0], dtype=np.float32),
            )
        )
    else:
        inputs = native_inputs
    native_weights = weights.detach().float().cpu().numpy()
    output = torch.zeros(
        (256, weights.shape[0]), device=values.device, dtype=torch.float32
    )
    source_hash, weight_hash = hashlib.sha256(), hashlib.sha256()
    offset_hash = hashlib.sha256()
    source_error = source_energy = 0.0
    native_source_error = native_source_energy = guided_source_error = (
        guided_source_energy
    ) = 0.0
    low_calls = high_calls = low_row_vectors = high_row_vectors = 0
    bitwidths = MODE_BITS[mode]
    work = WorkLedger(weights.shape[0]) if bitwidths is not None else None
    for group in range(values.shape[-1] // 256):
        chunk = inputs[:, :, group * 256 : (group + 1) * 256]
        source_energy += float(np.square(chunk.astype(np.float64)).sum())
        native_chunk = native_inputs[:, :, group * 256 : (group + 1) * 256]
        native_source_energy += float(np.square(native_chunk.astype(np.float64)).sum())
        native_guided = (1 - guidance_scale) * native_chunk[0].astype(
            np.float64
        ) + guidance_scale * native_chunk[1].astype(np.float64)
        guided_source_energy += float(np.square(native_guided).sum())
        if quantizer == "w8":
            prepared = torch.from_numpy(
                np.ascontiguousarray(chunk.reshape(256, 256))
            ).to(values.device)
            source_hash.update(np.ascontiguousarray(chunk).tobytes())
            reconstructed = chunk.astype(np.float64)
        else:
            prepared = encode_coordinates(
                chunk, bitwidths, device=values.device, arithmetic=range_arithmetic
            )
            for name, value in (prepared.observer_work or {}).items():
                observer_work[name] = observer_work.get(name, 0) + value
            prepared.update_hash(source_hash)
            reconstructed = prepared.reconstruction
            source_error += float(
                np.square(reconstructed - chunk.astype(np.float64)).sum()
            )
            for coordinate, source in enumerate(prepared.encodings):
                work.observe(source, coordinate)
            if folded_bypass:
                folded = encode_folded_coordinates(chunk, prepared)
                offset_hash.update(struct.pack("<I", group))
                folded.update_metadata_hash(offset_hash)
            if mean_bypass:
                coordinate_moments = [
                    source_means(chunk[index : index + 1], source)
                    for index, source in enumerate(prepared.encodings)
                ]
                moments = SourceMeans(
                    np.concatenate([item.original for item in coordinate_moments]),
                    np.concatenate([item.reconstructed for item in coordinate_moments]),
                )
        branch_reconstructed = (
            np.stack(
                (
                    reconstructed[0] - 0.5 * reconstructed[1],
                    reconstructed[0] + 0.5 * reconstructed[1],
                )
            )
            if transformed
            else reconstructed
        )
        errors = branch_reconstructed - native_chunk.astype(np.float64)
        native_source_error += float(np.square(errors).sum())
        guided_error = (1 - guidance_scale) * errors[0] + guidance_scale * errors[1]
        guided_source_error += float(np.square(guided_error).sum())
        for first in range(0, weights.shape[0], 128):
            bank, scales = weight_bank(
                native_weights[first : first + 128, group * 256 : (group + 1) * 256]
            )
            bank = bank[0]
            assert np.any(bank), "work ledger requires an active weight bank"
            weight_hash.update(struct.pack("<II", group, first))
            weight_hash.update(np.ascontiguousarray(bank).tobytes())
            weight_hash.update(scales.tobytes())
            if quantizer == "w8":
                columns = (
                    torch.from_numpy(np.ascontiguousarray(bank))
                    .to(values.device)
                    .float()
                )
                contribution = prepared @ columns
                contribution.mul_(torch.from_numpy(scales).to(values.device)[None])
                low_calls += 1
                low_row_vectors += 256
            else:
                contribution = (
                    folded.contribution(bank, scales)
                    if folded_bypass
                    else prepared.contribution(bank, scales)
                )
                low_calls += prepared.low_calls
                high_calls += prepared.high_calls
                low_row_vectors += prepared.low_row_vectors
                high_row_vectors += prepared.high_row_vectors
            if mean_bypass:
                metadata = weight_means(
                    native_weights[
                        first : first + 128, group * 256 : (group + 1) * 256
                    ],
                    bank,
                    scales,
                )
                contribution = correct(contribution, moments, metadata, mode="source")
            output[:, first : first + 128].add_(contribution)
    if transformed:
        # Restore [unconditional, conditional] before adding the original bias.
        mean = output[:128]
        half_delta = output[128:] * 0.5
        output = torch.cat((mean - half_delta, mean + half_delta))
    output.add_(bias.float()[None])
    result = output.reshape(2, 128, -1).to(torch.bfloat16)
    work_report = work.report() if work is not None else None
    legacy = (
        next(
            item["source_counts"]
            for item in work_report["alternatives"]
            if item["limit"] == 0 and item["reuse"] and item["low_format"] == "unsigned"
        )
        if work_report
        else {}
    )
    source_rows = (
        sum(
            item["rows"]
            for item in work_report["coordinates"].values()
            if item["bits"] == 9
        )
        if work_report
        else 0
    )
    return result, dict(
        mode=mode,
        source_range_arithmetic=range_arithmetic,
        range_observer_work=observer_work or None,
        source_coordinates="mean-full-delta" if transformed else "native-branches",
        coordinate_activation_bits=list(bitwidths) if bitwidths else None,
        source_payload_schema="raw-fp32-v1"
        if bitwidths is None
        else (
            "uniform-batched-v1"
            if bitwidths[0] == bitwidths[1]
            else "separate-coordinate-v1"
        ),
        affine_work=work_report,
        source_mean_bypass=mean_bypass,
        source_error_metrics_exclude_mean_bypass=mean_bypass or folded_bypass,
        floating_mean_bypass=folded_bypass,
        floating_offset_metadata_sha256=offset_hash.hexdigest()
        if folded_bypass
        else None,
        source_payload_hash_covers_original_integer_grid_only=folded_bypass,
        floating_offset_format="fp32-row-k256-v1" if folded_bypass else None,
        affine_work_offset_counts_cover_original_integer_center=folded_bypass,
        mean_bypass_work=dict(
            source_rows=256 * (values.shape[-1] // 256),
            original_mean_reduction_adds=255 * values.shape[-1],
            quantized_mean_integer_reduction_adds=255 * values.shape[-1],
            correction_vectors=values.shape[-1] * (weights.shape[0] // 128)
            if mean_bypass
            else 0,
            replacing_affine_offset_vectors=values.shape[-1] * (weights.shape[0] // 128)
            if folded_bypass
            else 0,
            extra_logical_header_bytes=2 * values.shape[-1] if folded_bypass else 0,
            lanes_per_vector=128,
            additional_matrix_products=0,
            extra_weight_difference_metadata_bytes=0,
            fp32_sum_cache_bytes_per_current_bank=512,
            target_pipeline_and_ports_not_implemented=True,
        )
        if mean_bypass or folded_bypass
        else None,
        branch_transform_scalar_operations=3
        * 128
        * (values.shape[-1] + weights.shape[0])
        if transformed
        else 0,
        guidance_scale_for_source_proxy=guidance_scale,
        branch_source_squared_error=native_source_error,
        branch_source_reference_energy=native_source_energy,
        guided_source_squared_error=guided_source_error,
        guided_source_reference_energy=guided_source_energy,
        input_shape=list(values.shape),
        output_shape=list(result.shape),
        source_payload_sha256=source_hash.hexdigest(),
        weight_grid_sha256=weight_hash.hexdigest(),
        source_squared_error=source_error,
        source_reference_energy=source_energy,
        source_relative_l2=float(np.sqrt(source_error / source_energy))
        if source_energy
        else None,
        executed_host_low_dot_calls=low_calls,
        executed_host_high_dot_calls=high_calls,
        executed_host_low_dot_row_vectors=low_row_vectors,
        executed_host_high_dot_row_vectors=high_row_vectors,
        equivalent_a9_context_source_rows=source_rows,
        equivalent_a9_high_seed_rows=legacy.get("high_seed_products", 0),
        equivalent_a9_exact_high_repeat_rows=legacy.get("exact_high_repeat_rows", 0),
        equivalent_a9_zero_high_rows=legacy.get("zero_high_rows", 0),
        output_bf16_bits_identity=array_identity(
            result.contiguous().view(torch.uint16).cpu().numpy()
        ),
    )


@contextmanager
def override_projections(model, mode, records, *, guidance_scale=3.0):
    originals = []
    try:
        for number, block in enumerate(model.transformer_blocks):
            for operation, layer in (
                ("self_attention_out", block.attn1.to_out[0]),
                ("ffn_last", block.ff.net[2]),
            ):
                originals.append((layer, "forward" in layer.__dict__, layer.forward))

                def forward(module, values, number=number, operation=operation):
                    result, evidence = projection(
                        values,
                        module.weight,
                        module.bias,
                        mode=mode,
                        guidance_scale=guidance_scale,
                    )
                    records.append(dict(block=number, operation=operation, **evidence))
                    return result

                layer.forward = MethodType(forward, layer)
        yield
    finally:
        for layer, had_override, forward in originals:
            if had_override:
                layer.forward = forward
            else:
                del layer.forward
