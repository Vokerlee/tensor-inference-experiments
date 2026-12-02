"""Bounded-batch encoded convolution using established 3D filter controls.

Fixed weight preparation is separate from current activation quantization.
Spatial paths process individual output frames; tensor paths use complete pairs
and an explicit spatial tail. This is a materialized numerical experiment,
not an optimized hardware transform, packed INT8 reader or SRAM schedule.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from block_scale_formats import encode
from convolution3d_mapper import map_regions
from convolution3d_runtime import (
    Prepared,
    encode_source,
    inverse,
    multiply,
    prepare as prepare_region,
)
from encoded_block_products import multiply as encoded_product
from winograd_reference import inverse_outputs, transform_inputs


@dataclass(frozen=True)
class Convolution:
    primary: Prepared
    tail: Prepared | None


def prepare(weight, kind="spatial-sfc46"):
    primary = prepare_region(weight, kind)
    tail = (
        None if kind.startswith("spatial-") else prepare_region(weight, "spatial-sfc46")
    )
    return Convolution(primary, tail)


def spatial(patches, plan):
    """One output frame per patch, keeping temporal taps in the reduction axis."""
    if (
        patches.ndim != 5
        or patches.shape[2:] != (3, 6, 6)
        or not plan.kind.startswith("spatial-")
        or patches.shape[1] != plan.channels
        or patches.device != plan.weights.codes.device
        or patches.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or (torch.is_grad_enabled() and patches.requires_grad)
        or not torch.isfinite(patches).all()
    ):
        raise ValueError("single-frame spatial convolution patches required")
    regions, channels = patches.shape[:2]
    selected = patches.permute(0, 2, 1, 3, 4).reshape(regions, 3 * channels, 6, 6)
    if plan.kind == "spatial-f2":
        pieces = torch.cat(
            [selected[..., y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
        )
        source = transform_inputs(pieces, plan.source_transform)
    else:
        source = torch.einsum(
            "mci,pi->pmc", selected.float().flatten(2), plan.source_transform
        ).contiguous()
    padded = functional.pad(source, (0, plan.weights.codes.shape[1] - source.shape[-1]))
    codes, scales = encode(padded.reshape(*source.shape[:2], -1, 256), "linear")
    products, work = encoded_product(codes, scales, plan.weights)
    work["conditional_zero_gated_vectors"] = int(
        (codes.ne(0).any(-1)[..., None] & plan.rhs_nonzero[:, None]).sum()
    )
    if plan.kind == "spatial-f2":
        tiles = inverse_outputs(products, plan.output_transform)
        output = (
            tiles.reshape(2, 2, regions, products.shape[-1], 2, 2)
            .permute(2, 3, 0, 4, 1, 5)
            .reshape(regions, products.shape[-1], 4, 4)
        )
    else:
        output = torch.einsum("pmn,po->mno", products, plan.output_transform).reshape(
            regions, products.shape[-1], 4, 4
        )
    return (
        output[:, :, None],
        work,
        dict(
            maximum_padded_transformed_source_bytes=padded.numel() * 4,
            maximum_encoded_source_bytes=codes.numel() + scales.numel() * 4,
            maximum_plane_product_bytes=products.numel() * 4,
        ),
    )


def convolution(
    values,
    prepared,
    bias=None,
    *,
    padding=(0, 0, 0),
    tile_batch=16,
    inverse_graph="default"
):
    plan = prepared.primary
    if (
        values.ndim != 5
        or values.shape[1] != plan.channels
        or values.device != plan.weights.codes.device
        or inverse_graph not in ("default", "temporal-factorized")
        or (inverse_graph != "default" and plan.factored_inverse is None)
    ):
        raise ValueError(
            "matching input channels/device and supported inverse graph required"
        )
    peaks = dict(
        maximum_padded_transformed_source_bytes=0,
        maximum_encoded_source_bytes=0,
        maximum_plane_product_bytes=0,
        maximum_inverse_output_bytes=0,
    )
    counts = dict(primary_integer_partial_vectors=0, tail_integer_partial_vectors=0)

    def consumer(current, *, tail=False):
        selected = prepared.tail if tail else plan
        if selected.kind.startswith("spatial-"):
            output, work, current_peaks = spatial(current, selected)
        else:
            state = encode_source(current, selected)
            products, work = multiply(state, selected)
            output = inverse(products, selected, len(current), graph=inverse_graph)
            current_peaks = dict(
                maximum_padded_transformed_source_bytes=state.codes.numel() * 4,
                maximum_encoded_source_bytes=state.codes.numel()
                + state.scales.numel() * 4,
                maximum_plane_product_bytes=products.numel() * 4,
            )
        current_peaks["maximum_inverse_output_bytes"] = output.numel() * 4
        for key, value in current_peaks.items():
            peaks[key] = max(peaks[key], value)
        counts[
            (
                "tail_integer_partial_vectors"
                if tail
                else "primary_integer_partial_vectors"
            )
        ] += work["integer_partial_vectors"]
        return output, work

    output, stats = map_regions(
        values,
        plan.weights.codes.shape[-1],
        consumer,
        bias,
        padding=padding,
        temporal_tile=1 if prepared.tail is None else 2,
        tail_consume=(
            (lambda current: consumer(current, tail=True))
            if prepared.tail is not None
            else None
        ),
        tile_batch=tile_batch,
    )
    plans = (plan,) if prepared.tail is None else (plan, prepared.tail)
    stats.update(
        scheme=plan.kind,
        inverse_graph=inverse_graph,
        tail_scheme=prepared.tail.kind if prepared.tail else None,
        K=256,
        N=128,
        activation_format="linear-int8",
        weight_format="linear-int8",
        prepared_weight_code_bytes=sum(item.weights.codes.numel() for item in plans),
        prepared_weight_scale_bytes=sum(
            item.weights.scales.numel() * 4 for item in plans
        ),
        prepared_rhs_flag_bytes=sum(item.rhs_nonzero.numel() for item in plans),
        **peaks,
        **counts,
    )
    return output, stats
