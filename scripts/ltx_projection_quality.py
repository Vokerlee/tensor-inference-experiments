"""Model-side projection interventions for paired native LTX step tests.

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

MODES = ("w8", "a8w8", "a9w8")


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
def projection(values, weights, bias, *, mode):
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
    inputs = values.detach().float().cpu().numpy()
    native_weights = weights.detach().float().cpu().numpy()
    output = torch.zeros(
        (256, weights.shape[0]), device=values.device, dtype=torch.float32
    )
    source_hash, weight_hash = hashlib.sha256(), hashlib.sha256()
    source_error = source_energy = 0.0
    low_calls = high_calls = 0
    source_rows = high_seed_rows = high_repeat_rows = high_zero_rows = 0
    for group in range(values.shape[-1] // 256):
        chunk = inputs[:, :, group * 256 : (group + 1) * 256]
        source_energy += float(np.square(chunk.astype(np.float64)).sum())
        if mode == "w8":
            prepared = torch.from_numpy(
                np.ascontiguousarray(chunk.reshape(256, 256))
            ).to(values.device)
            source_hash.update(np.ascontiguousarray(chunk).tobytes())
        else:
            encoded = (
                encode9(chunk) if mode == "a9w8" else encode8(chunk, mode="zero-point8")
            )
            prepared = prepare(encoded, device=values.device)
            for array in (encoded.codes, encoded.steps, encoded.centers):
                source_hash.update(np.ascontiguousarray(array).tobytes())
            source_error += float(
                np.square(encoded.reconstructed() - chunk.astype(np.float64)).sum()
            )
            if mode == "a9w8":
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
        for first in range(0, weights.shape[0], 128):
            bank, scales = weight_bank(
                native_weights[first : first + 128, group * 256 : (group + 1) * 256]
            )
            bank = bank[0]
            weight_hash.update(struct.pack("<II", group, first))
            weight_hash.update(np.ascontiguousarray(bank).tobytes())
            weight_hash.update(scales.tobytes())
            if mode == "w8":
                columns = (
                    torch.from_numpy(np.ascontiguousarray(bank))
                    .to(values.device)
                    .float()
                )
                contribution = prepared @ columns
                contribution.mul_(torch.from_numpy(scales).to(values.device)[None])
            else:
                _, contribution = product(prepared, bank, scales)
                high_calls += int(mode == "a9w8")
            output[:, first : first + 128].add_(contribution)
            low_calls += 1
    output.add_(bias.float()[None])
    result = output.reshape(2, 128, -1).to(torch.bfloat16)
    return result, dict(
        mode=mode,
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
def override_projections(model, mode, records):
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
                        values, module.weight, module.bias, mode=mode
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
