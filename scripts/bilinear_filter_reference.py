"""Numeric controls for small flat bilinear filters and current-group scales.

Dense small transforms here are a numerical oracle, not a claimed hardware
implementation. A physical implementation must share common subexpressions
and price transforms, packed metadata, buffers and weight residency.
"""

from math import ceil

import torch
import torch.nn.functional as functional

from block_scale_formats import multiply, prepare
from winograd_streaming import product


def evaluate(patches, weight, forms, *, format="linear"):
    if (
        patches.ndim != 4
        or weight.ndim != 4
        or weight.shape[1] != patches.shape[1]
        or patches.shape[-2:] != (forms.extent, forms.extent)
        or weight.shape[-2:] != (forms.kernel_size, forms.kernel_size)
        or format not in ("linear", "pot", "bf16")
        or patches.device != weight.device
    ):
        raise ValueError("matching complete dense convolution patches required")
    b, g, a = forms.torch(dtype=torch.float32, device=patches.device)
    source = torch.einsum("mci,pi->pmc", patches.float().flatten(2), b).contiguous()
    coefficients = torch.einsum(
        "nck,pk->pcn", weight.float().flatten(2), g
    ).contiguous()
    channels, outputs = weight.shape[1], weight.shape[0]
    if format == "bf16":
        block = 128
        padded = ceil(channels / block) * block
        source = functional.pad(source, (0, padded - channels)).bfloat16()
        coefficients = functional.pad(
            coefficients, (0, 0, 0, padded - channels)
        ).bfloat16()
        products = None
        for first in range(0, padded, block):
            partial = product(
                source[:, :, first : first + block].contiguous(),
                coefficients[:, first : first + block].contiguous(),
            )
            products = partial if products is None else products + partial
        stats = {
            "weight_payload_bytes": coefficients.numel() * 2,
            "weight_scale_bytes": 0,
            "activation_groups": 0,
            "output_dequant_scalar_multiplications": 0,
        }
    else:
        block = 256
        weights = prepare(coefficients, format, block)
        products, work = multiply(source, weights, format)
        stats = {
            "weight_payload_bytes": weights.codes.numel(),
            "weight_scale_bytes": weights.scales.numel() * 4,
            **work,
        }
    output = torch.einsum("pmn,po->mno", products, a).reshape(
        len(patches), outputs, forms.tile, forms.tile
    )
    stats.update(
        K=block,
        N=128,
        real_products=forms.products,
        input_vectors=forms.products
        * len(patches)
        * ceil(channels / block)
        * ceil(outputs / 128),
        transformed_source_values=source.numel(),
    )
    return output, stats
