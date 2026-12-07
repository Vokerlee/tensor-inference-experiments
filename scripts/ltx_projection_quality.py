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
from cuda_affine_group import prepare, product
from high_fifo_reference import plan
from post_affine_control import encode as encode8
from unsigned_affine9 import encode as encode9

MODES = ("w8", "a8w8", "a9w8", "d4d-w8", "d4d-a8w8", "d4d-a9w8")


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
    source_error = source_energy = 0.0
    native_source_error = native_source_energy = guided_source_error = (
        guided_source_energy
    ) = 0.0
    low_calls = high_calls = 0
    source_rows = high_seed_rows = high_repeat_rows = high_zero_rows = 0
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
            encoded = (
                encode9(chunk)
                if quantizer == "a9w8"
                else encode8(chunk, mode="zero-point8")
            )
            prepared = prepare(encoded, device=values.device)
            for array in (encoded.codes, encoded.steps, encoded.centers):
                source_hash.update(np.ascontiguousarray(array).tobytes())
            reconstructed = encoded.reconstructed()
            source_error += float(
                np.square(reconstructed - chunk.astype(np.float64)).sum()
            )
            if quantizer == "a9w8":
                for batch in range(2):
                    refs = plan(
                        (encoded.codes[batch] >> 8).astype(np.uint8), degree_limit=0
                    )
                    raw = refs.references
                    source_rows += len(raw)
                    high_zero_rows += int(np.count_nonzero(raw == 65535))
                    high_seed_rows += int(np.count_nonzero(raw == np.arange(len(raw))))
                    high_repeat_rows += int(
                        np.count_nonzero((raw != 65535) & (raw != np.arange(len(raw))))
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
            else:
                _, contribution = product(prepared, bank, scales)
                high_calls += int(quantizer == "a9w8")
            output[:, first : first + 128].add_(contribution)
            low_calls += 1
    if transformed:
        # Restore [unconditional, conditional] before adding the original bias.
        mean = output[:128]
        half_delta = output[128:] * 0.5
        output = torch.cat((mean - half_delta, mean + half_delta))
    output.add_(bias.float()[None])
    result = output.reshape(2, 128, -1).to(torch.bfloat16)
    return result, dict(
        mode=mode,
        source_coordinates="mean-full-delta" if transformed else "native-branches",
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
        equivalent_a9_context_source_rows=source_rows,
        equivalent_a9_high_seed_rows=high_seed_rows,
        equivalent_a9_exact_high_repeat_rows=high_repeat_rows,
        equivalent_a9_zero_high_rows=high_zero_rows,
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
