"""Quantize each source pixel once; gather overlapping integer-code windows.

The materialized Torch representation is a numerical oracle, not a streaming
hardware implementation. Codes use byte storage even for the logical INT4
mode. Payload counters distinguish original values from allocated padding.
"""

from dataclasses import dataclass
from math import ceil

import torch
import torch.nn.functional as functional

from winograd_input_encoding import scale_exponents


@dataclass(frozen=True)
class GridWindows:
    codes: torch.Tensor  # [windows, padded channels, extent, extent]
    exponents: torch.Tensor  # [windows, channel groups, extent, extent]
    group: int

    def reconstructed(self) -> torch.Tensor:
        exponents = self.exponents.repeat_interleave(self.group, dim=1)
        return torch.ldexp(self.codes.float(), exponents)


@dataclass(frozen=True)
class ProducerGrid:
    codes: torch.Tensor  # [N, padded C, padded H, padded W]
    exponents: torch.Tensor  # [N, channel groups, grid H, grid W]
    shape: tuple[int, int, int, int]
    group: int
    spatial: int
    bits: int
    origin: int = 0  # first spatial cell begins here in original coordinates

    def reconstructed(self) -> torch.Tensor:
        scales = self.exponents.repeat_interleave(self.group, 1)
        scales = scales.repeat_interleave(self.spatial, 2).repeat_interleave(self.spatial, 3)
        values = torch.ldexp(self.codes.float(), scales)
        _, channels, height, width = self.shape
        first = -self.origin
        return values[:, :channels, first:first + height, first:first + width]

    def statistics(self) -> dict:
        batch, channels, height, width = self.shape
        original = batch * channels * height * width
        return {
            "source_bits": self.bits, "source_group": self.group,
            "source_spatial_grid": self.spatial,
            "source_grid_origin": self.origin,
            "source_scale_scope": "nonoverlapping producer spatial/channel cells",
            "source_original_values": original,
            "source_allocated_values": self.codes.numel(),
            "source_observer_groups": self.exponents.numel(),
            "source_unique_payload_bytes": ceil(original * self.bits / 8),
            "source_padded_payload_bytes": ceil(self.codes.numel() * self.bits / 8),
            "source_exponent_bytes_int16": 2 * self.exponents.numel(),
            "source_code_torch_storage_bytes": self.codes.numel(),
            "source_observer_values_per_group": self.group * self.spatial ** 2,
        }

    def windows(self, first: int, last: int, *, tile: int = 2,
                padding: int = 1) -> GridWindows:
        """Gather original source codes/scales; boundary padding is exact zero."""
        batch, _, height, width = self.shape
        output_height, output_width = height + 2 * padding - 2, width + 2 * padding - 2
        if (tile not in (2, 4) or padding not in (0, 1)
                or min(output_height, output_width) < 1):
            raise ValueError("supported Winograd tile and nonempty convolution output required")
        rows, columns = ceil(output_height / tile), ceil(output_width / tile)
        if not 0 <= first < last <= batch * rows * columns:
            raise ValueError("nonempty window interval within source required")
        device = self.codes.device
        indices = torch.arange(first, last, device=device)
        images = indices // (rows * columns)
        offset = torch.arange(tile + 2, device=device)
        y = ((indices // columns) % rows * tile - padding)[:, None] + offset
        x = (indices % columns * tile - padding)[:, None] + offset
        valid = (y[:, :, None] >= 0) & (y[:, :, None] < height)
        valid = valid & (x[:, None, :] >= 0) & (x[:, None, :] < width)
        y = y.clamp(0, height - 1) - self.origin
        x = x.clamp(0, width - 1) - self.origin
        channels = torch.arange(self.codes.shape[1], device=device)
        codes = self.codes[images[:, None, None, None], channels[None, :, None, None],
                           y[:, None, :, None], x[:, None, None, :]]
        groups = torch.arange(self.exponents.shape[1], device=device)
        exponents = self.exponents[images[:, None, None, None], groups[None, :, None, None],
                                   y[:, None, :, None] // self.spatial,
                                   x[:, None, None, :] // self.spatial]
        return GridWindows(torch.where(valid[:, None], codes, 0),
                           torch.where(valid[:, None], exponents, 0), self.group)


def quantize(values: torch.Tensor, *, group: int = 32, spatial: int = 4,
             bits: int = 8, origin: int = 0) -> ProducerGrid:
    """POT max scaling on disjoint cells, before any convolution-window reuse."""
    if (values.ndim != 4 or min(values.shape) < 1 or not values.is_floating_point()
            or group not in (32, 128, 256) or spatial not in (1, 2, 4, 8)
            or bits not in (4, 8) or not isinstance(origin, int)
            or not -spatial < origin <= 0 or not torch.isfinite(values).all()):
        raise ValueError("finite NCHW tensor and supported source grid/precision required")
    batch, channels, height, width = values.shape
    leading = -origin
    grid_height = ceil((height + leading) / spatial)
    grid_width = ceil((width + leading) / spatial)
    padded = functional.pad(values.float(), (leading, (-(width + leading)) % spatial,
                                            leading, (-(height + leading)) % spatial,
                                            0, (-channels) % group))
    grouped = padded.reshape(batch, -1, group, grid_height, spatial, grid_width, spatial)
    maximum = grouped.abs().amax((2, 4, 6))
    exponents = scale_exponents(maximum, bits)
    scales = torch.ldexp(torch.ones_like(maximum), exponents)
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("source scale outside finite positive FP32 domain")
    limit = (1 << (bits - 1)) - 1
    codes = (grouped / scales[:, :, None, :, None, :, None]).round().clamp(-limit, limit)
    return ProducerGrid(codes.reshape(padded.shape).to(torch.int8), exponents,
                        tuple(values.shape), group, spatial, bits, origin)
