"""Bounded real causal-convolution samples without assuming future chunks."""

import torch
import torch.nn.functional as functional


def padded_source(values, cache, padding):
    padding = list(padding)
    if cache is not None and padding[4] > 0:
        values = torch.cat((cache.to(values.device), values), dim=2)
        padding[4] -= cache.shape[2]
    return functional.pad(values, padding)


def temporal_pairs(source: torch.Tensor, output_shape, count: int):
    """Gather [pairs,4,M,C*9] for unit-stride dense 3x3x3 output pairs.

    source is the actual cache-combined, causally padded native argument.
    Positions are deterministic, evenly spaced over batch/output spatial rows.
    A singleton native output has no pair; no inter-call lookahead is invented.
    """
    if (source.ndim != 5 or len(output_shape) != 5 or min(source.shape) < 1
            or min(output_shape) < 1 or count < 1 or source.shape[0] != output_shape[0]
            or tuple(source.shape[2:]) != tuple(size + 2 for size in output_shape[2:])):
        raise ValueError("padded unit-stride 3x3x3 source and matching output shape required")
    batch, _, time, height, width = output_shape
    rows = min(count, batch * height * width)
    positions = torch.linspace(0, batch * height * width - 1, rows,
                               device=source.device).round().long()
    example = positions // (height * width)
    top, left = positions // width % height, positions % width
    channels = torch.arange(source.shape[1], device=source.device)
    offset = torch.arange(3, device=source.device)
    pairs = []
    for first in range(0, time - 1, 2):
        frames = torch.arange(first, first + 4, device=source.device)
        values = source[example[None, :, None, None, None],
                        channels[None, None, :, None, None],
                        frames[:, None, None, None, None],
                        top[None, :, None, None, None] + offset[None, None, None, :, None],
                        left[None, :, None, None, None] + offset[None, None, None, None, :]]
        pairs.append(values.reshape(4, rows, -1))
    result = (torch.stack(pairs) if pairs else
              source.new_empty((0, 4, rows, source.shape[1] * 9)))
    return result, positions


def spatial_rows(source: torch.Tensor, positions: torch.Tensor, height: int, width: int,
                 first_frame: int, frames: int, *, order="channel-major"):
    """Gather a bounded spatial row batch from already padded source frames."""
    if (source.ndim != 5 or positions.ndim != 1 or positions.dtype != torch.int64
            or min(height, width, frames) < 1 or first_frame < 0
            or first_frame + frames > source.shape[2]
            or source.shape[-2:] != (height + 2, width + 2)
            or (positions < 0).any() or (positions >= source.shape[0] * height * width).any()
            or order not in ("channel-major", "tap-major")):
        raise ValueError("valid padded frames and output spatial positions required")
    example = positions // (height * width)
    top, left = positions // width % height, positions % width
    channels = torch.arange(source.shape[1], device=source.device)
    offset = torch.arange(3, device=source.device)
    time = torch.arange(first_frame, first_frame + frames, device=source.device)
    values = source[example[None, :, None, None, None],
                    channels[None, None, :, None, None],
                    time[:, None, None, None, None],
                    top[None, :, None, None, None] + offset[None, None, None, :, None],
                    left[None, :, None, None, None] + offset[None, None, None, None, :]]
    if order == "tap-major":
        values = values.permute(0, 1, 3, 4, 2)
    return values.reshape(frames, len(positions), -1)
