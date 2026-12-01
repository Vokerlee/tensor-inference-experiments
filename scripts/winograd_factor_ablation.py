"""Matched numerical controls for transformed activation and weight quantization.

Every case uses FP32 products, identical K slices and inverse transforms.
Mixed/FP32 controls are mathematical experiments, not proposed K256 FP32
hardware modes. Additional comparison runs are not deployed correction GEMMs.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from integer_winograd import IntegerWeights, prepare as prepare_integer
from winograd_input_encoding import scale_exponents
from winograd_reference import inverse_outputs, transform_weights, transforms
from winograd_streaming import map_tiles


@dataclass(frozen=True)
class Prepared:
    original: torch.Tensor
    integer: IntegerWeights
    reconstructed: torch.Tensor
    tile: int


def prepare(weight: torch.Tensor, *, tile: int = 4, block: int = 256) -> Prepared:
    if weight.ndim != 4 or block not in (128, 256) or not torch.isfinite(weight).all():
        raise ValueError("finite dense 3x3 weights and K128/256 required")
    scheme = transforms(tile, dtype=torch.float32, device=weight.device)
    original = transform_weights(weight, scheme)
    integer = prepare_integer(original, block)
    original = functional.pad(original, (0, 0, 0, integer.codes.shape[1] - original.shape[1]))
    return Prepared(original, integer, integer.reconstructed(), tile)


def multiply(source: torch.Tensor, weights: Prepared, *, quantize_activation: bool,
             quantize_weight: bool, observer: str = "direct") -> tuple[torch.Tensor, dict]:
    if (source.ndim != 3 or source.shape[0] != weights.original.shape[0]
            or source.shape[-1] != weights.integer.channels or not torch.isfinite(source).all()
            or source.device != weights.original.device or min(source.shape) < 1
            or observer not in ("direct", "legacy-log")):
        raise ValueError("finite matching [planes,rows,channels] source required")
    padded = functional.pad(source.float(), (0, weights.original.shape[1] - source.shape[-1]))
    block = weights.integer.block
    groups = padded.reshape(*padded.shape[:2], -1, block)
    if quantize_activation:
        maximum = groups.abs().amax(-1)
        exponents = (scale_exponents(maximum, 8) if observer == "direct" else torch.where(
            maximum > 0, (maximum / 127).log2().ceil(), 0).int())
        scale = torch.ldexp(torch.ones_like(maximum), exponents)
        if not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("activation scale outside finite positive FP32 domain")
        codes = (groups / scale[..., None]).round().clamp(-127, 127)
        groups = torch.ldexp(codes, exponents[..., None])
    right = weights.reconstructed if quantize_weight else weights.original
    output = None
    for index in range(groups.shape[-2]):
        partial = torch.bmm(groups[:, :, index].contiguous(),
                            right[:, index * block:(index + 1) * block].contiguous())
        output = partial if output is None else output + partial
    if not torch.isfinite(output).all():
        raise ValueError("nonfinite transformed product")
    return output, {
        "quantized_activation": quantize_activation, "quantized_weight": quantize_weight,
        "observer": observer,
        "activation_groups_observed": groups.numel() // block if quantize_activation else 0,
        "numerical_reduction_block": block,
        "fp32_reference_partial_products": groups.shape[0] * groups.shape[1]
                                            * groups.shape[2] * right.shape[-1],
        "not_a_physical_fp32_array_mode": True,
    }


def convolution(values: torch.Tensor, weights: Prepared, bias=None, *,
                quantize_activation: bool, quantize_weight: bool, tile_batch: int = 64,
                padding: int = 1, observer: str = "direct"):
    scheme = transforms(weights.tile, dtype=torch.float32, device=values.device)
    totals = {"activation_groups_observed": 0, "fp32_reference_partial_products": 0,
              "quantized_activation": quantize_activation, "quantized_weight": quantize_weight,
              "observer": observer,
              "numerical_reduction_block": weights.integer.block,
              "not_a_physical_fp32_array_mode": True}

    def consume(source):
        result, stats = multiply(source, weights, quantize_activation=quantize_activation,
                                 quantize_weight=quantize_weight, observer=observer)
        for key in ("activation_groups_observed", "fp32_reference_partial_products"):
            totals[key] += stats[key]
        return inverse_outputs(result, scheme)

    result, layout = map_tiles(values, weights.original.shape[-1], consume, bias, tile=weights.tile,
                               padding=padding, tile_batch=tile_batch)
    return result, {**layout, **totals}
