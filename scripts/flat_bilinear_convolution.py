"""Bounded-batch convolution oracle for exact flat bilinear filter forms.

Uses the shared tile mapper and existing K-partial quantized products. Flat
transforms are numerical controls; no optimized hardware transform schedule
or SRAM-capacity claim follows from a Python batch size.
"""

from dataclasses import dataclass

import torch

from block_scale_formats import FORMATS, Weights, multiply, prepare as prepare_weights
from winograd_streaming import map_tiles


@dataclass(frozen=True)
class Prepared:
    weights: Weights
    source: torch.Tensor
    output: torch.Tensor
    tile: int
    extent: int


def prepare(weight, *, format, tile=4, block=256, scheme=None):
    if (
        scheme is None
        or weight.ndim != 4
        or min(weight.shape) < 1
        or weight.shape[-2:] != (3, 3)
        or scheme.kernel_size != 3
        or scheme.tile != tile
        or scheme.extent != tile + 2
    ):
        raise ValueError("matching flat forms and dense3x3 convolution required")
    source, kernel, output = scheme.torch(dtype=torch.float32, device=weight.device)
    coefficients = torch.einsum(
        "nck,pk->pcn", weight.float().flatten(2), kernel
    ).contiguous()
    return Prepared(
        prepare_weights(coefficients, format, block),
        source,
        output,
        tile,
        scheme.extent,
    )


def convolution(values, prepared, bias=None, *, format, tile_batch=64, padding=1):
    weights = prepared.weights
    if values.device != prepared.source.device or values.shape[1] != weights.channels:
        raise ValueError("matching prepared channels and device required")
    totals = {
        "activation_format": format,
        "weight_format": weights.format,
        "activation_scale_bits_per_group": FORMATS[format],
        "weight_scale_bits_per_group": FORMATS[weights.format],
        "weight_groups": weights.scales.numel(),
        "weight_scale_logical_bits": weights.scales.numel() * FORMATS[weights.format],
        "K": weights.block,
        "N": 128,
        "real_products": weights.codes.shape[0],
        "activation_bits": 8,
        "weight_bits": 8,
        "activation_groups": 0,
        "activation_scale_logical_bits": 0,
        "integer_partial_vectors": 0,
        "output_dequant_scalar_multiplications": 0,
    }

    def transform(patches):
        return torch.einsum(
            "mci,pi->pmc", patches.float().flatten(2), prepared.source
        ).contiguous()

    def consume(source):
        products, work = multiply(source, weights, format)
        for key, value in work.items():
            totals[key] += value
        return torch.einsum("pmn,po->mno", products, prepared.output).reshape(
            source.shape[1], weights.codes.shape[-1], prepared.tile, prepared.tile
        )

    result, layout = map_tiles(
        values,
        weights.codes.shape[-1],
        consume,
        bias,
        tile=prepared.tile,
        padding=padding,
        tile_batch=tile_batch,
        source_transform=transform,
    )
    return result, {**layout, **totals}
