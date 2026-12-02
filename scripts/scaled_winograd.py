"""INT8 Winograd with explicit established operand-scale formats."""

from dataclasses import dataclass

import torch

from block_scale_formats import FORMATS, Weights, multiply, prepare as prepare_weights
from winograd_reference import (
    inverse_outputs,
    transform_inputs,
    transform_weights,
    transforms,
)
from winograd_streaming import map_tiles


@dataclass(frozen=True)
class Prepared:
    weights: Weights
    tile: int
    scheme: object = None


def prepare(
    weight: torch.Tensor, *, format: str, tile: int = 4, block: int = 256, scheme=None
):
    if weight.ndim != 4 or weight.shape[-2:] != (3, 3):
        raise ValueError("dense 3x3 convolution weights required")
    scheme = (
        transforms(tile, dtype=torch.float32, device=weight.device)
        if scheme is None
        else scheme
    )
    if (
        scheme.tile != tile
        or scheme.extent != tile + 2
        or scheme.input.device != weight.device
    ):
        raise ValueError("matching spatial extent, output tile and device required")
    return Prepared(
        prepare_weights(transform_weights(weight, scheme), format, block), tile, scheme
    )


def convolution(
    values: torch.Tensor,
    prepared: Prepared,
    bias=None,
    *,
    format: str,
    tile_batch: int = 64,
    padding: int = 1
):
    weights = prepared.weights
    scheme = prepared.scheme
    if scheme is None:
        scheme = transforms(prepared.tile, dtype=torch.float32, device=values.device)
    totals = {
        "activation_format": format,
        "weight_format": weights.format,
        "activation_scale_bits_per_group": FORMATS[format],
        "weight_scale_bits_per_group": FORMATS[weights.format],
        "weight_groups": weights.scales.numel(),
        "weight_scale_logical_bits": weights.scales.numel() * FORMATS[weights.format],
        "K": weights.block,
        "N": 128,
        "activation_bits": 8,
        "weight_bits": 8,
        "activation_groups": 0,
        "activation_scale_logical_bits": 0,
        "integer_partial_vectors": 0,
        "output_dequant_scalar_multiplications": 0,
    }

    def consume(source):
        output, stats = multiply(source, weights, format)
        for key, value in stats.items():
            totals[key] += value
        return inverse_outputs(output, scheme)

    result, layout = map_tiles(
        values,
        weights.codes.shape[-1],
        consume,
        bias,
        tile=prepared.tile,
        padding=padding,
        tile_batch=tile_batch,
        source_transform=lambda patches: transform_inputs(patches, scheme),
    )
    return result, {**layout, **totals}
