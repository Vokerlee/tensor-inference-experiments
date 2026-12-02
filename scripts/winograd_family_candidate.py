"""Frozen-region numerical controls for existing verified transform families."""

from math import ceil

import torch
import torch.nn.functional as functional

from block_scale_formats import multiply, prepare
from winograd_reference import inverse_outputs, transform_inputs, transform_weights
from winograd_streaming import product


def evaluate(patches, weight, scheme, *, format="linear"):
    if (
        patches.ndim != 4
        or weight.ndim != 4
        or weight.shape[1] != patches.shape[1]
        or patches.shape[-2:] != (scheme.extent, scheme.extent)
        or weight.shape[-2:] != (3, 3)
        or format not in ("linear", "pot", "bf16")
    ):
        raise ValueError("matching complete dense convolution patches required")
    source = transform_inputs(patches, scheme)
    coefficients = transform_weights(weight, scheme)
    channels, outputs = weight.shape[1:2][0], weight.shape[0]
    if format == "bf16":
        block = 128
        padded = ceil(channels / block) * block
        source = functional.pad(source, (0, padded - channels)).bfloat16()
        coefficients = functional.pad(
            coefficients, (0, 0, 0, padded - channels)
        ).bfloat16()
        result = None
        for first in range(0, padded, block):
            partial = product(
                source[:, :, first : first + block].contiguous(),
                coefficients[:, first : first + block].contiguous(),
            )
            result = partial if result is None else result + partial
        stats = {
            "weight_payload_bytes": coefficients.numel() * 2,
            "weight_scale_bytes": 0,
            "activation_groups": 0,
            "output_dequant_scalar_multiplications": 0,
        }
    else:
        block = 256
        weights = prepare(coefficients, format, block)
        result, work = multiply(source, weights, format)
        stats = {
            "weight_payload_bytes": weights.codes.numel(),
            "weight_scale_bytes": weights.scales.numel() * 4,
            **work,
        }
    output = inverse_outputs(result, scheme)
    stats.update(
        K=block,
        N=128,
        input_vectors=scheme.extent**2
        * len(patches)
        * ceil(channels / block)
        * ceil(outputs / 128),
        transformed_source_values=source.numel(),
    )
    return output, stats
