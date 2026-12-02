"""Encoded 3D convolution controls on a common 2x4x4 output region.

Established direct/spatial/full-tensor methods share the existing K256 INT8
encoding and selected product backend. These materialized numerical oracles
are not packed INT8 readers or physical timing/buffer/energy models.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil

import torch
import torch.nn.functional as functional

from block_scale_formats import Weights, encode, prepare as prepare_weights
from encoded_block_products import multiply as encoded_product
from symbolic_fourier_46 import sfc4_46
from tensor_filter_forms import axis_f2, lift_spatial, tensor_product
from winograd_reference import (
    Transforms,
    inverse_outputs,
    transform_inputs,
    transform_weights,
    transforms,
)


SCHEMES = (
    "direct-im2col",
    "spatial-f2",
    "spatial-sfc46",
    "full-3d-f2",
    "temporal-f2-spatial-sfc46",
)
_ROWS = {
    "direct-im2col": 32,
    "spatial-f2": 8,
    "spatial-sfc46": 2,
    "full-3d-f2": 4,
    "temporal-f2-spatial-sfc46": 1,
}


@dataclass(frozen=True)
class Prepared:
    kind: str
    channels: int
    weights: Weights
    source_transform: torch.Tensor | Transforms | None
    output_transform: torch.Tensor | Transforms | None
    rhs_nonzero: torch.Tensor
    factored_inverse: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass(frozen=True)
class EncodedSource:
    codes: torch.Tensor
    scales: torch.Tensor
    regions: int
    lhs_nonzero: torch.Tensor


def _floating(values):
    return (
        isinstance(values, torch.Tensor)
        and values.device.type in ("cpu", "cuda")
        and values.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and (not torch.is_grad_enabled() or not values.requires_grad)
        and bool(torch.isfinite(values).all())
    )


@lru_cache(maxsize=2)
def descriptor(kind):
    """Immutable exact descriptor; no floating or quantization guarantee."""
    axis = axis_f2()
    if kind == "full-3d-f2":
        result = tensor_product(axis, tensor_product(axis, axis))
    elif kind == "temporal-f2-spatial-sfc46":
        result = tensor_product(axis, lift_spatial(sfc4_46()))
    else:
        raise ValueError("full tensor-product scheme required")
    result.verify()
    return result


def prepare(weight, kind):
    """Prepare weight-only transforms/codes once; no activation calibration."""
    if (
        kind not in SCHEMES
        or not _floating(weight)
        or weight.ndim != 5
        or weight.shape[-3:] != (3, 3, 3)
        or min(weight.shape) < 1
    ):
        raise ValueError(
            "known scheme and finite inference-only [N,C,3,3,3] weights required"
        )
    outputs, channels = weight.shape[:2]
    source = output = None
    factored = None
    if kind == "direct-im2col":
        coefficients = (
            weight.reshape(outputs, channels, 27)
            .permute(2, 1, 0)
            .reshape(1, 27 * channels, outputs)
            .contiguous()
        )
    elif kind.startswith("spatial-"):
        spatial = weight.permute(0, 2, 1, 3, 4).reshape(outputs, 3 * channels, 3, 3)
        if kind == "spatial-f2":
            source = output = transforms(2, dtype=torch.float32, device=weight.device)
            coefficients = transform_weights(spatial, source)
        else:
            source, kernel, output = sfc4_46().torch(
                dtype=torch.float32, device=weight.device
            )
            coefficients = torch.einsum(
                "nck,pk->pcn", spatial.float().flatten(2), kernel
            ).contiguous()
    else:
        forms = descriptor(kind)
        source, kernel, output = (
            torch.from_numpy(getattr(forms, name).copy()).to(
                device=weight.device, dtype=torch.float32
            )
            for name in ("source", "kernel", "output")
        )
        output = output / forms.denominator
        coefficients = torch.einsum(
            "nck,pk->pcn", weight.float().flatten(2), kernel
        ).contiguous()
        if kind == "temporal-f2-spatial-sfc46":
            spatial = sfc4_46().torch(dtype=torch.float32, device=weight.device)[2]
            temporal = (
                torch.tensor(
                    [[1, 1, 1, 0], [0, 1, -1, -1]],
                    dtype=torch.float32,
                    device=weight.device,
                )
                / 2
            )
            factored = spatial, temporal
    weights = prepare_weights(coefficients, "linear", 256)
    rhs = (
        functional.pad(weights.codes, (0, (-outputs) % 128))
        .reshape(len(weights.codes), -1, 256, ceil(outputs / 128), 128)
        .ne(0)
        .any(2)
        .any(-1)
    )
    return Prepared(kind, channels, weights, source, output, rhs, factored)


def lower(patches, prepared):
    """FP32 transformed source in [planes,rows,reduction] order."""
    if (
        not _floating(patches)
        or patches.ndim != 5
        or min(patches.shape) < 1
        or patches.shape[1:] != (prepared.channels, 4, 6, 6)
        or patches.device != prepared.weights.codes.device
    ):
        raise ValueError(
            "finite inference-only [regions,C,4,6,6] matching patches required"
        )
    regions, channels = patches.shape[:2]
    if prepared.kind == "direct-im2col":
        rows = torch.stack(
            [
                patches[:, :, t : t + 3, y : y + 3, x : x + 3]
                for t in range(2)
                for y in range(4)
                for x in range(4)
            ],
            1,
        )
        return (
            rows.reshape(regions * 32, channels, 27)
            .transpose(1, 2)
            .reshape(1, regions * 32, 27 * channels)
            .float()
            .contiguous()
        )
    if prepared.kind.startswith("spatial-"):
        selected = (
            torch.cat([patches[:, :, t : t + 3] for t in range(2)])
            .permute(0, 2, 1, 3, 4)
            .reshape(2 * regions, 3 * channels, 6, 6)
        )
        if prepared.kind == "spatial-f2":
            pieces = torch.cat(
                [selected[..., y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
            )
            return transform_inputs(pieces, prepared.source_transform)
    else:
        selected = (
            torch.cat(
                [patches[..., y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
            )
            if prepared.kind == "full-3d-f2"
            else patches
        )
    return torch.einsum(
        "mci,pi->pmc", selected.float().flatten(2), prepared.source_transform
    ).contiguous()


def encode_source(patches, prepared):
    source = lower(patches, prepared)
    padded = functional.pad(
        source, (0, prepared.weights.codes.shape[1] - source.shape[-1])
    )
    codes, scales = encode(padded.reshape(*source.shape[:2], -1, 256), "linear")
    return EncodedSource(codes, scales, len(patches), codes.ne(0).any(-1))


def multiply(source, prepared):
    """Use encoded operands once; zero flags describe conditional issue counts."""
    if (
        type(source.regions) is not int
        or source.regions < 1
        or source.codes.ndim != 4
        or source.codes.shape[1] != _ROWS[prepared.kind] * source.regions
        or source.lhs_nonzero.shape != source.codes.shape[:-1]
        or source.lhs_nonzero.dtype != torch.bool
        or source.lhs_nonzero.device != source.codes.device
    ):
        raise ValueError(
            "matching encoded common-region rows and activity flags required"
        )
    products, work = encoded_product(source.codes, source.scales, prepared.weights)
    gated = int((source.lhs_nonzero[..., None] & prepared.rhs_nonzero[:, None]).sum())
    work.update(
        conditional_zero_gated_vectors=gated,
        weight_code_bytes=prepared.weights.codes.numel(),
        weight_scale_bytes=prepared.weights.scales.numel() * 4,
        source_code_bytes=source.codes.numel(),
        source_scale_bytes=source.scales.numel() * 4,
        logical_real_products=source.codes.shape[0],
        logical_source_rows=source.codes.shape[1],
        Kgroups=source.codes.shape[2],
        Npanels=ceil(prepared.weights.codes.shape[-1] / 128),
        one_n128_k256_rhs_code_bytes=256 * 128,
        all_planes_n128_k256_rhs_code_bytes=source.codes.shape[0] * 256 * 128,
        prepared_rhs_flag_bytes=prepared.rhs_nonzero.numel(),
        source_lhs_flag_bytes=source.lhs_nonzero.numel(),
        zero_flag_scope="Conditional windows from encoded flags; execution follows the selected backend/outer row-elision context",
        scope="Materialized encoded arrays and K256/N128 issue geometry, not physical transfers, latency or energy",
    )
    return products, work


def inverse(products, prepared, regions, *, graph="default"):
    """Common-region FP32 inverse; graph changes require numerical comparison."""
    outputs = prepared.weights.codes.shape[-1]
    if (
        type(regions) is not int
        or regions < 1
        or not _floating(products)
        or products.dtype != torch.float32
        or products.shape
        != (len(prepared.weights.codes), _ROWS[prepared.kind] * regions, outputs)
        or products.device != prepared.weights.codes.device
        or graph not in ("default", "temporal-factorized")
        or (graph == "temporal-factorized" and prepared.factored_inverse is None)
    ):
        raise ValueError(
            "matching FP32 plane products, regions and supported inverse graph required"
        )
    if graph == "temporal-factorized":
        spatial, temporal = prepared.factored_inverse
        first = torch.einsum(
            "tpmn,po->tmno", products.reshape(4, 46, regions, outputs), spatial
        )
        return torch.einsum("at,tmno->mnao", temporal, first).reshape(
            regions, outputs, 2, 4, 4
        )
    if prepared.kind == "direct-im2col":
        return products[0].reshape(regions, 2, 4, 4, outputs).permute(0, 4, 1, 2, 3)
    if prepared.kind == "spatial-f2":
        tiles = inverse_outputs(products, prepared.output_transform)
        result = (
            tiles.reshape(2, 2, 2 * regions, outputs, 2, 2)
            .permute(2, 3, 0, 4, 1, 5)
            .reshape(2 * regions, outputs, 4, 4)
        )
        return result.reshape(2, regions, outputs, 4, 4).permute(1, 2, 0, 3, 4)
    result = torch.einsum("pmn,po->mno", products, prepared.output_transform)
    if prepared.kind == "spatial-sfc46":
        return result.reshape(2, regions, outputs, 4, 4).permute(1, 2, 0, 3, 4)
    if prepared.kind == "full-3d-f2":
        return (
            result.reshape(2, 2, regions, outputs, 2, 2, 2)
            .permute(2, 3, 4, 0, 5, 1, 6)
            .reshape(regions, outputs, 2, 4, 4)
        )
    return result.reshape(regions, outputs, 2, 4, 4)
