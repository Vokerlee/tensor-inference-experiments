"""Offline source-window/digit diagnostics, without weights or matrix products."""

import numpy as np
import torch

from exact_dyadic_packing import normalize_integer
from one_sided_post_precision import split256
from producer_grid import quantize
from producer_headroom_headers import statistics
from winograd_input_encoding import scale_exponents


TRANSFORM = np.array(
    [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.int32
)


def windows(values):
    """6x6 patches -> four region-major 4x4 windows; pad channel cells to K256."""
    if values.ndim != 4 or values.shape[-2:] != (6, 6):
        raise ValueError("region/channel/6/6 data or metadata required")
    result = np.stack(
        [
            values[..., y : y + 4, x : x + 4]
            for y, x in ((0, 0), (0, 2), (2, 0), (2, 2))
        ],
        axis=1,
    )
    return result.reshape(4 * len(values), *values.shape[1:-2], 4, 4)


def cells(values):
    channels = values.shape[1]
    values = np.pad(values, ((0, 0), (0, (-channels) % 256), (0, 0), (0, 0)))
    return (
        values.reshape(len(values), -1, 2, 128, 4, 4)
        .transpose(0, 1, 2, 4, 5, 3)
        .reshape(len(values), -1, 32, 128)
    )


def source(patches):
    grid = quantize(torch.from_numpy(patches), group=128, spatial=1, bits=8)
    padded = np.pad(patches, ((0, 0), (0, (-patches.shape[1]) % 128), (0, 0), (0, 0)))
    flat = padded.reshape(len(padded), -1, 128, 6, 6).transpose(0, 1, 3, 4, 2)
    codes = (
        grid.codes.numpy().reshape(len(padded), -1, 128, 6, 6).transpose(0, 1, 3, 4, 2)
    )
    stat = statistics(flat, codes, grid.exponents.numpy())
    metadata = []
    for array, pad in (
        (stat.packets, 31 << 9),
        (stat.code_energy, 0),
        (stat.residual_q8_squared_upper, 0),
        (grid.exponents.numpy(), 0),
    ):
        array = np.pad(
            array,
            ((0, 0), (0, (-array.shape[1]) % 2), (0, 0), (0, 0)),
            constant_values=pad,
        )
        array = windows(array)
        metadata.append(array.reshape(len(array), -1, 32))
    return (
        grid,
        cells(windows(patches)),
        cells(windows(grid.codes.numpy())),
        metadata,
        stat,
    )


def transformed(aligned, reference):
    count, groups = aligned.shape[:2]
    image = (
        aligned.reshape(count, groups, 2, 4, 4, 128)
        .transpose(0, 1, 2, 5, 3, 4)
        .reshape(count, groups * 256, 4, 4)
    )
    wide = (
        (TRANSFORM @ image @ TRANSFORM.T)
        .transpose(2, 3, 0, 1)
        .reshape(16, count, groups * 256)
    )
    exponents = np.broadcast_to(reference[None], (16, *reference.shape)).copy()
    return normalize_integer(wide, exponents)[:2]


def digit_statistics(codes):
    low, high = split256(codes)
    shape = (*codes.shape[:2], -1, 256)
    low_present = np.any(low.reshape(shape) != 0, axis=-1)
    high_count = np.count_nonzero(high.reshape(shape), axis=-1)
    return dict(
        digit_vectors=np.sum(low_present + (high_count > 0).astype(np.int32), axis=0),
        high_nonzeros=high_count,
        high_maximum=np.max(np.abs(high.reshape(shape).astype(np.int32)), axis=-1),
        zero_coordinate_rows=np.sum(~low_present & (high_count == 0), axis=0),
    )


def single_window_quantization(values):
    maximum = np.max(np.abs(values), axis=(-1, -2))
    e = scale_exponents(torch.from_numpy(maximum), 8).numpy()
    q = np.rint(np.ldexp(values.astype(np.float64), -e[..., None, None])).astype(
        np.int32
    )
    assert np.abs(q).max(initial=0) <= 127
    return q, e


def squared_error(values, codes, reference):
    reconstructed = np.ldexp(codes.astype(np.float64), reference[..., None, None])
    return np.sum((reconstructed - values) ** 2, axis=(-1, -2))
