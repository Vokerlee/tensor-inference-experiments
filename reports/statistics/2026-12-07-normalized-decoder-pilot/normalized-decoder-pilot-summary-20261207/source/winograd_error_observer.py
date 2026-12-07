"""Common-output F2/F4 quantization probes with stable residual projections.

The raw input is always one 6x6 patch and the output one 4x4 patch. Four F2
subtiles and one F4 tile share that contract. Static projections incorporate
both changed weights and the inverse transform; no receiving product chooses
an execution path. Small observations are estimates, not error certificates.
"""

from dataclasses import dataclass
from math import ceil

import torch
import torch.nn.functional as functional

from block_scale_formats import encode, prepare as prepare_weights
from linear_error_sketch import prepare as prepare_sketch
from winograd_reference import (
    inverse_outputs,
    transform_inputs,
    transform_weights,
    transforms,
)
from winograd_streaming import product


@dataclass(frozen=True)
class Prepared:
    weights: object
    tile: int
    projection: torch.Tensor
    receiving: torch.Tensor
    coefficient_error: torch.Tensor
    reference: torch.Tensor

    def observer(self, dtype):
        return prepare_sketch(self.receiving, self.coefficient_error, dtype=dtype)


def subtile_inputs(patches, tile, *, dtype=torch.float32):
    if patches.ndim != 4 or patches.shape[-2:] != (6, 6) or tile not in (2, 4):
        raise ValueError("common [rows,C,6,6] patches and F2/F4 required")
    scheme = transforms(tile, dtype=dtype, device=patches.device)
    selected = (
        patches
        if tile == 4
        else torch.cat(
            [patches[:, :, y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)], dim=0
        )
    )
    return transform_inputs(selected, scheme)


def restore_products(products, tile):
    scheme = transforms(tile, dtype=products.dtype, device=products.device)
    pieces = inverse_outputs(products, scheme)
    if tile == 4:
        return pieces
    rows = pieces.shape[0] // 4
    return (
        pieces.reshape(2, 2, rows, pieces.shape[1], 2, 2)
        .permute(2, 3, 0, 4, 1, 5)
        .reshape(rows, pieces.shape[1], 4, 4)
    )


def flatten_source(source, tile):
    """[P,rows*(4 for F2),C] -> [rows,transform features]."""
    if tile == 4:
        return source.permute(1, 0, 2).flatten(1)
    return source.reshape(16, 4, -1, source.shape[-1]).permute(2, 1, 0, 3).flatten(1)


def flatten_patches(patches):
    return patches.permute(0, 2, 3, 1).flatten(1)


def prepare(weight, projection, *, tile=4, format="pot"):
    if (
        weight.ndim != 4
        or weight.shape[-2:] != (3, 3)
        or projection.ndim != 4
        or projection.shape[:3] != (weight.shape[0], 4, 4)
        or min(projection.shape) < 1
        or tile not in (2, 4)
        or projection.device != weight.device
    ):
        raise ValueError(
            "dense kernel, common 4x4 output projections and F2/F4 required"
        )
    scheme = transforms(tile, dtype=torch.float32, device=weight.device)
    coefficients = transform_weights(weight, scheme)
    receiving_weights = prepare_weights(coefficients, format, 256)
    grouped = receiving_weights.codes.double().reshape(
        coefficients.shape[0], -1, 256, weight.shape[0]
    )
    quantized = (grouped * receiving_weights.scales.double()[:, :, None]).reshape(
        coefficients.shape[0], -1, weight.shape[0]
    )[:, : weight.shape[1]]
    rank, channels = projection.shape[-1], weight.shape[1]
    reference = torch.zeros(
        6, 6, channels, rank, dtype=torch.float64, device=weight.device
    )
    for y in range(3):
        for x in range(3):
            reference[y : y + 4, x : x + 4] += torch.einsum(
                "nc,nhwr->hwcr", weight[:, :, y, x].double(), projection.double()
            )
    combined = torch.zeros_like(reference)
    projected = []
    regions = [(0, 0)] if tile == 4 else [(y, x) for y in (0, 2) for x in (0, 2)]
    exact_scheme = transforms(tile, dtype=torch.float64, device=weight.device)
    extent = tile + 2
    for y, x in regions:
        region = projection[:, y : y + tile, x : x + tile].double()
        inverse_projection = torch.einsum(
            "hp,wq,nhwr->pqnr", exact_scheme.output, exact_scheme.output, region
        )
        z = torch.einsum("pcn,pnr->pcr", quantized, inverse_projection.flatten(0, 1))
        projected.append(z)
        combined[y : y + extent, x : x + extent] += torch.einsum(
            "pi,qj,pqcr->ijcr",
            exact_scheme.input,
            exact_scheme.input,
            z.reshape(extent, extent, channels, rank),
        )
    receiving = torch.stack(projected).reshape(-1, rank)
    delta = (combined - reference).reshape(-1, rank)
    return Prepared(
        receiving_weights,
        tile,
        projection,
        receiving,
        delta,
        reference.reshape(-1, rank),
    )


def evaluate(patches, prepared):
    """Execute a sampled candidate once and expose its quantization residual.

    Practical residuals use the actual FP32 transform. Static projection algebra
    is FP64; their difference includes transform-rounding effects that this cheap
    observer does not itself compute. Report the resulting discrepancy against
    full outputs instead of treating the estimate as a numerical certificate.
    """
    source = subtile_inputs(patches, prepared.tile)
    weights = prepared.weights
    padded = functional.pad(source, (0, weights.codes.shape[1] - source.shape[2]))
    groups = padded.reshape(*padded.shape[:2], -1, 256)
    codes, scale = encode(groups, weights.format)
    reconstructed = (codes.float() * scale[..., None]).reshape(padded.shape)[
        :, :, : source.shape[2]
    ]
    result = None
    for group in range(groups.shape[2]):
        partial = product(
            codes[:, :, group].to(torch.bfloat16).contiguous(),
            weights.codes[:, group * 256 : (group + 1) * 256]
            .to(torch.bfloat16)
            .contiguous(),
        )
        partial = partial * scale[:, :, group, None] * weights.scales[:, group, None, :]
        result = partial if result is None else result + partial
    output = restore_products(result, prepared.tile)
    return (
        output,
        flatten_source(reconstructed - source, prepared.tile),
        {
            "integer_partial_vectors": source.shape[0]
            * source.shape[1]
            * groups.shape[2]
            * ceil(output.shape[1] / 128),
            "activation_groups_observed": scale.numel(),
            "raw_patch_values": patches.numel(),
            "transformed_source_values": source.numel(),
            "residual_values": source.numel(),
            "weight_code_bytes": weights.codes.numel(),
            "weight_scale_bytes": weights.scales.numel()
            * weights.scales.element_size(),
            "K": 256,
            "N": 128,
        },
    )


def evaluate_bf16(patches, weight, *, tile=4):
    """Existing BF16 K128 lowering as a strong shape-dependent control.

    This is a separate numerical reference, without an error observer. Keeping
    this control prevents crediting INT8 F4 for regions where BF16 F4 already
    needs the same number of input vectors and generally preserves more bits.
    """
    scheme = transforms(tile, dtype=torch.float32, device=weight.device)
    source = subtile_inputs(patches, tile)
    coefficients = transform_weights(weight, scheme)
    channels = source.shape[-1]
    padded_channels = ceil(channels / 128) * 128
    source = functional.pad(source, (0, padded_channels - channels)).bfloat16()
    coefficients = functional.pad(
        coefficients, (0, 0, 0, padded_channels - channels)
    ).bfloat16()
    result = None
    for first in range(0, padded_channels, 128):
        partial = product(
            source[:, :, first : first + 128].contiguous(),
            coefficients[:, first : first + 128].contiguous(),
        )
        result = partial if result is None else result + partial
    output = restore_products(result, tile)
    return output, {
        "K": 128,
        "N": 128,
        "bf16_partial_vectors": source.shape[0]
        * source.shape[1]
        * (padded_channels // 128)
        * ceil(weight.shape[0] / 128),
        "bf16_weight_payload_bytes": coefficients.numel() * 2,
        "scope": "BF16 transformed operands and ordered FP32 partials; numerical control, no target-energy claim",
    }
