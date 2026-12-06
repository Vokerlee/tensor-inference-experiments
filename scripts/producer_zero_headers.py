"""Explicit zero-aware pixel128 headers from an existing current-cell maximum.

ZERO is a proposed reserved INT16 word, not part of the old exponent format.
The numerical grid retains semantic I32 exponents for reference compatibility;
a deployed stream uses only tagged I16 metadata and decodes ZERO as exponent0.
No additional source-code scan or matrix product generates the tag.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional

from producer_coordinate_stream import Headers
from producer_grid import ProducerGrid
from winograd_input_encoding import scale_exponents


ZERO = -32768


@dataclass(frozen=True)
class TaggedProducer:
    grid: ProducerGrid
    headers: torch.Tensor


@torch.inference_mode()
def quantize(values):
    """The existing pixel128 POT8 arithmetic, exporting its maximum==0 bit.

    Maximum, scale and code generation execute once. The existing grid and its
    semantic exponents are reference-side state, not another required hardware
    metadata plane. Writer packing, header ports and downstream queues remain
    explicit implementation obligations.
    """
    if (
        values.ndim != 4
        or min(values.shape) < 1
        or not values.is_floating_point()
        or not torch.isfinite(values).all()
    ):
        raise ValueError("a finite floating NCHW source is required")
    n, c, h, w = values.shape
    padded = functional.pad(values.float(), (0, 0, 0, 0, 0, (-c) % 128))
    cells = padded.reshape(n, -1, 128, h, w)
    maximum = cells.abs().amax(2)
    exponents = scale_exponents(maximum, 8)
    scales = torch.ldexp(torch.ones_like(maximum), exponents)
    if (
        not torch.isfinite(scales).all()
        or not (scales > 0).all()
        or (exponents.abs() > 1000).any()
    ):
        raise ValueError("finite positive source scales and bounded exponents required")
    codes = (cells / scales[:, :, None]).round().clamp(-127, 127).to(torch.int8)
    headers = torch.where(maximum > 0, exponents, ZERO).to(torch.int16)
    grid = ProducerGrid(
        codes.reshape(padded.shape),
        exponents,
        tuple(values.shape),
        group=128,
        spatial=1,
        bits=8,
    )
    return TaggedProducer(grid, headers)


def prepare_headers(tags, *, channels):
    """Determine the original common exponent using only tagged metadata."""
    if (
        tags.dtype != np.int16
        or tags.ndim != 4
        or len(tags) < 1
        or type(channels) is not int
        or not 1 <= channels <= 256
        or tags.shape[1:] != ((channels + 127) // 128, 4, 4)
        or np.any((tags != ZERO) & ((tags < -1000) | (tags > 1000)))
    ):
        raise ValueError("bounded I16/ZERO window headers and liveK<=256 required")
    active = tags != ZERO
    minimum = np.where(active, tags, 10000).min((1, 2, 3)).astype(np.int32)
    maximum = np.where(active, tags, -10000).max((1, 2, 3)).astype(np.int32)
    common = np.where(
        active.any((1, 2, 3)), np.maximum(minimum, maximum - 6), 0
    ).astype(np.int16)
    common.flags.writeable = False
    return Headers(common, channels, 0, tags.size)


class MetadataHeaders:
    """Frozen6x6 reference gather, retaining only caller-owned tagged metadata.

    No source-code pointer is retained. The concatenated four-window metadata
    view is offline numerical access, not a physical gather/port implementation.
    Virtual padding in a general image feeder must explicitly emit ZERO tags.
    """

    def __init__(self, tags, channels):
        if (
            tags.dtype != np.int16
            or tags.ndim != 4
            or tags.shape[-2:] != (6, 6)
            or type(channels) is not int
            or channels < 1
            or tags.shape[1] != (channels + 127) // 128
        ):
            raise ValueError(
                "pixel128 tagged6x6 metadata matching live channels required"
            )
        self.tags, self.channels = tags, channels

    def __call__(self, first_channel):
        if (
            type(first_channel) is not int
            or first_channel % 256
            or not 0 <= first_channel < self.channels
        ):
            raise ValueError("a valid alignedK256 stripe is required")
        channels = min(256, self.channels - first_channel)
        first = first_channel // 128
        values = self.tags[:, first : first + (channels + 127) // 128]
        windows = np.concatenate(
            [
                values[:, :, y : y + 4, x : x + 4]
                for y, x in ((0, 0), (0, 2), (2, 0), (2, 2))
            ]
        )
        return prepare_headers(windows, channels=channels)
