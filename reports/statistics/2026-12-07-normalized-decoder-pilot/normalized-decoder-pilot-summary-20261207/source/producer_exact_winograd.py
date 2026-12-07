"""Producer pixel codes through a common-K integer F2 transform.

Reuses existing POT producer encoding/headroom alignment and the full-signed
INT8 digit executor. No post-transform activation quantizer is used by the exact-digit
route. FP32 inverse/scales remain because prepared W8 scales vary by coordinate.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional

from array_evidence_audit import array_identity
from one_sided_post_precision import digit_product, encode_limit
from producer_grid import GridWindows, ProducerGrid, quantize
from producer_grid_winograd import shift_round
from winograd_error_observer import restore_products
from winograd_input_encoding import _axis


@dataclass(frozen=True)
class AlignedK:
    codes: torch.Tensor
    exponents: torch.Tensor
    statistics: dict


@dataclass(frozen=True)
class Source:
    grid: ProducerGrid
    windows: GridWindows
    codes: np.ndarray
    exponents: np.ndarray
    statistics: dict


def reconcile_k(windows):
    """One common exponent across all producer subgroups in each K256/window."""
    codes, exponents, group = windows.codes, windows.exponents, windows.group
    if (
        group not in (32, 128, 256)
        or codes.dtype != torch.int8
        or codes.ndim != 4
        or min(codes.shape) < 1
        or codes.shape[1] % group
        or codes.shape[-2:] != (4, 4)
        or exponents.dtype != torch.int32
        or exponents.device != codes.device
        or exponents.shape != (len(codes), codes.shape[1] // group, 4, 4)
        or (codes == -128).any()
        or (exponents.abs() > 1000).any()
    ):
        raise ValueError(
            "symmetric INT8 F2 windows with complete producer groups required"
        )
    channel_padding = (-codes.shape[1]) % 256
    padded = functional.pad(codes, (0, 0, 0, 0, 0, channel_padding))
    metadata = functional.pad(exponents, (0, 0, 0, 0, 0, channel_padding // group))
    grouped = padded.reshape(len(codes), -1, 256 // group, group, 4, 4)
    active = grouped.ne(0).any(3)
    metadata = metadata.reshape(len(codes), -1, 256 // group, 4, 4)
    axes = (2, 3, 4)
    minimum = torch.where(active, metadata, 10000).amin(axes)
    maximum = torch.where(active, metadata, -10000).amax(axes)
    live = active.any(axes)
    reference = torch.where(live, torch.maximum(minimum, maximum - 6), 0)
    shifts = torch.where(active, reference[:, :, None, None, None] - metadata, 0)
    aligned = shift_round(grouped.to(torch.int32), shifts[:, :, :, None].clamp(-30, 30))
    assert aligned.abs().max() <= 8128
    # Oracle diagnostics; these double expansions are not deployed observer work.
    changed = torch.ldexp(
        aligned.double(), reference[:, :, None, None, None, None]
    ) != torch.ldexp(grouped.double(), metadata[:, :, :, None])
    spreads = torch.where(live, maximum - minimum, 0)
    values, counts = torch.unique(spreads, return_counts=True)
    return AlignedK(
        aligned.reshape(padded.shape),
        reference,
        dict(
            headroom_bits=6,
            source_window_allocated_values=padded.numel(),
            source_values_changed_by_alignment=int(changed.sum()),
            active_scale_cells=int(active.sum()),
            source_positions_requiring_right_shift=int(((shifts > 0) & active).sum()),
            scale_spread_histogram={
                str(int(k)): int(v) for k, v in zip(values, counts)
            },
            maximum_scale_spread=int(spreads.max()),
        ),
    )


def tile_major(values, regions, *, planes=False):
    if planes:
        return (
            values.reshape(16, regions, 4, *values.shape[2:])
            .transpose(0, 2, 1, *range(3, values.ndim + 1))
            .reshape(values.shape)
        )
    return (
        values.reshape(regions, 4, *values.shape[1:])
        .transpose(1, 0, *range(2, values.ndim + 1))
        .reshape(values.shape)
    )


def prepare_source(patches, group=128):
    if (
        patches.dtype != np.float32
        or patches.ndim != 4
        or patches.shape[-2:] != (6, 6)
        or min(patches.shape) < 1
    ):
        raise ValueError("nonempty FP32 R,C,6,6 patches required")
    grid = quantize(torch.from_numpy(patches), spatial=1, group=group, bits=8)
    return prepare_grid(grid)


def prepare_grid(grid):
    """Consume an already encoded symmetric pixel grid without requantizing it."""
    if (
        not isinstance(grid, ProducerGrid)
        or grid.spatial != 1
        or grid.bits != 8
        or grid.origin != 0
        or grid.shape[-2:] != (6, 6)
    ):
        raise ValueError("a symmetric INT8 pixel grid of frozen6x6 patches is required")
    regions, channels = grid.shape[:2]
    windows = grid.windows(0, 4 * regions, tile=2, padding=0)
    aligned = reconcile_k(windows)
    wide = _axis(_axis(aligned.codes, 2).transpose(-1, -2), 2).transpose(-1, -2)
    assert wide.abs().max() <= 32512
    wide = wide.permute(2, 3, 0, 1).flatten(0, 1).contiguous().numpy()
    codes = tile_major(wide, regions, planes=True)
    exponents = tile_major(aligned.exponents.numpy(), regions)
    return Source(
        grid,
        windows,
        codes,
        exponents,
        dict(
            producer_codes=array_identity(grid.codes.numpy()),
            producer_exponents=array_identity(grid.exponents.numpy()),
            patch_local_source_counters=grid.statistics(),
            transformed_code_identity=array_identity(codes),
            common_exponent_identity=array_identity(exponents),
            source_window_live_values=4 * regions * channels * 16,
            **aligned.statistics,
        ),
    )


def execute_codes(codes, exponents, weights, bias):
    """Actual source digit dots with one prepared post-transform W8 bank."""
    if (
        codes.dtype != np.int32
        or exponents.dtype != np.int32
        or codes.ndim != 3
        or weights.ndim != 3
        or weights.dtype != np.float32
        or codes.shape[0] != 16
        or weights.shape[0] != 16
        or codes.shape[1] % 4
        or codes.shape[2] < weights.shape[1]
        or exponents.shape != (16, codes.shape[1], (weights.shape[1] + 255) // 256)
    ):
        raise ValueError(
            "tile-major integer coefficients and one exponent per plane/window/K group required"
        )
    accumulator = None
    records = []
    for group, first in enumerate(range(0, weights.shape[1], 256)):
        left = codes[:, :, first : min(first + 256, weights.shape[1])]
        right = encode_limit(weights[:, first : first + 256].transpose(0, 2, 1), 127)
        rhs = right.codes.transpose(0, 2, 1)
        integer, work = digit_product(left, rhs, (32639, 127))
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            partial = np.ldexp(integer.astype(np.float32), exponents[:, :, group, None])
            partial = partial * right.steps[:, None, :]
        if not np.isfinite(partial).all():
            raise ValueError("group retirement exceeded the finite FP32 contract")
        accumulator = partial if accumulator is None else accumulator + partial
        records.append(
            dict(
                channel_start=first,
                source_codes=array_identity(left),
                source_exponents=array_identity(exponents[:, :, group]),
                weight_codes=array_identity(rhs),
                weight_steps=array_identity(right.steps),
                integer_output_identity=array_identity(integer),
                **work,
            )
        )
    output = restore_products(torch.from_numpy(accumulator), 2).numpy()
    if bias is not None:
        output += bias[None, :, None, None]
    if not np.isfinite(output).all():
        raise ValueError("inverse exceeded the finite FP32 contract")
    return output, records


def evaluate(source, weights, bias):
    exponents = np.broadcast_to(source.exponents[None], (16, *source.exponents.shape))
    return execute_codes(source.codes, exponents, weights, bias)
