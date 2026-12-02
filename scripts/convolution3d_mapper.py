"""Bounded patch batches for dense stride-one 3x3x3 convolution experiments.

Consumes actual inner-Conv3d arguments after any parent context preparation.
Spatial tails are padded/cropped explicitly. An odd temporal tail uses a
three-frame consumer, never a synthesized future frame or discarded output pair.
This materialized tensor mapper is not a target SRAM or bank schedule.
"""

from math import ceil, prod

import torch
import torch.nn.functional as functional


WORK_FIELDS = (
    "activation_groups",
    "activation_scale_logical_bits",
    "integer_partial_vectors",
    "conditional_zero_gated_vectors",
    "output_dequant_scalar_multiplications",
)


def patches(source, first, last, grid, temporal_tile, temporal_offset=0):
    """Gather at most last-first source patches; no full im2col allocation."""
    _, times, rows, columns = grid
    index = torch.arange(first, last, device=source.device)
    batch = index // (times * rows * columns)
    top = index // columns % rows * 4
    left = index % columns * 4
    time = index // (rows * columns) % times * temporal_tile + temporal_offset
    channel = torch.arange(source.shape[1], device=source.device)
    dt = torch.arange(temporal_tile + 2, device=source.device)
    dy = dx = torch.arange(6, device=source.device)
    values = source[
        batch[:, None, None, None, None],
        channel[None, :, None, None, None],
        time[:, None, None, None, None] + dt[None, None, :, None, None],
        top[:, None, None, None, None] + dy[None, None, None, :, None],
        left[:, None, None, None, None] + dx[None, None, None, None, :],
    ]
    return values, (batch, time, top, left)


def map_regions(
    values,
    outputs,
    consume,
    bias=None,
    *,
    padding=(0, 0, 0),
    temporal_tile=2,
    tail_consume=None,
    tile_batch=16,
):
    """Map [R,C,T+2,6,6] patches to [R,N,T,4,4] and sum declared work.

    Consumer returns (FP32 output tiles, work dict). Bias is added in FP32 before
    converting each tile back to the input dtype. For T=2, a nonempty odd tail
    requires tail_consume with T=1. All spatial padded rows are still computed
    and charged through consumer work; only stores are cropped.
    """
    if (
        not isinstance(values, torch.Tensor)
        or values.ndim != 5
        or min(values.shape) < 1
        or values.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or (torch.is_grad_enabled() and values.requires_grad)
        or not torch.isfinite(values).all()
        or type(outputs) is not int
        or outputs < 1
        or not isinstance(padding, tuple)
        or len(padding) != 3
        or any(type(p) is not int or p < 0 for p in padding)
        or type(temporal_tile) is not int
        or temporal_tile not in (1, 2)
        or type(tile_batch) is not int
        or tile_batch < 1
    ):
        raise ValueError(
            "finite inference NCTHW source and valid dense geometry required"
        )
    if bias is not None and (
        not isinstance(bias, torch.Tensor)
        or bias.shape != (outputs,)
        or bias.device != values.device
        or bias.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or not torch.isfinite(bias).all()
        or (torch.is_grad_enabled() and bias.requires_grad)
    ):
        raise ValueError("matching finite inference bias required")
    time, height, width = (
        size + 2 * p - 2 for size, p in zip(values.shape[2:], padding)
    )
    if min(time, height, width) < 1:
        raise ValueError("nonempty dense convolution output required")
    if temporal_tile == 2 and time % 2 and tail_consume is None:
        raise ValueError(
            "odd temporal output requires an explicit single-frame consumer"
        )
    pt, ph, pw = padding
    source = functional.pad(
        values, (pw, pw + (-width) % 4, ph, ph + (-height) % 4, pt, pt)
    )
    rows, columns = ceil(height / 4), ceil(width / 4)
    result = torch.empty(
        values.shape[0],
        outputs,
        time,
        rows * 4,
        columns * 4,
        device=values.device,
        dtype=values.dtype,
    )
    work = dict(
        output_shape=[values.shape[0], outputs, time, height, width],
        temporal_tile=temporal_tile,
        temporal_tail_frames=time % temporal_tile,
        spatial_tail=[height % 4, width % 4],
        tile_batch=tile_batch,
        tile_batches=0,
        maximum_patch_batch=0,
        maximum_patch_bytes=0,
        padded_source_bytes=source.numel() * source.element_size(),
        padded_output_bytes=result.numel() * result.element_size(),
        valid_output_scalars=values.shape[0] * outputs * time * height * width,
        evaluated_output_scalars=0,
        paired_regions=0,
        single_frame_regions=0,
        scope="Materialized mapper bytes/work, not target storage, timing, traffic or energy",
        **{key: 0 for key in WORK_FIELDS},
    )
    groups = [(temporal_tile, time // temporal_tile, 0, consume)]
    if temporal_tile == 2 and time % 2:
        groups.append((1, 1, time - 1, tail_consume))
    for tile, count, offset, consumer in groups:
        grid = (values.shape[0], count, rows, columns)
        for first in range(0, prod(grid), tile_batch):
            last = min(first + tile_batch, prod(grid))
            current, positions = patches(source, first, last, grid, tile, offset)
            output, counters = consumer(current)
            if (
                output.shape != (last - first, outputs, tile, 4, 4)
                or output.dtype != torch.float32
                or output.device != values.device
                or not torch.isfinite(output).all()
            ):
                raise ValueError(
                    "consumer must return matching finite FP32 output tiles"
                )
            if bias is not None:
                output = output + bias.float()[None, :, None, None, None]
            converted = output.to(values.dtype)
            if not torch.isfinite(converted).all():
                raise ValueError("output or bias overflows the requested storage dtype")
            batch, time_position, top, left = positions
            channel = torch.arange(outputs, device=values.device)
            dt = torch.arange(tile, device=values.device)
            dy = dx = torch.arange(4, device=values.device)
            result[
                batch[:, None, None, None, None],
                channel[None, :, None, None, None],
                time_position[:, None, None, None, None]
                + dt[None, None, :, None, None],
                top[:, None, None, None, None] + dy[None, None, None, :, None],
                left[:, None, None, None, None] + dx[None, None, None, None, :],
            ] = converted
            for key in WORK_FIELDS:
                value = counters.get(key, 0)
                if type(value) is not int or value < 0:
                    raise ValueError(
                        "consumer work fields require nonnegative integer counts"
                    )
                work[key] += value
            work["tile_batches"] += 1
            work["maximum_patch_batch"] = max(work["maximum_patch_batch"], last - first)
            work["maximum_patch_bytes"] = max(
                work["maximum_patch_bytes"], current.numel() * current.element_size()
            )
            work["evaluated_output_scalars"] += output.numel()
            work["paired_regions" if tile == 2 else "single_frame_regions"] += (
                last - first
            )
    work["spatial_padded_output_scalars"] = (
        work["evaluated_output_scalars"] - work["valid_output_scalars"]
    )
    return result[..., :height, :width].contiguous(), work
