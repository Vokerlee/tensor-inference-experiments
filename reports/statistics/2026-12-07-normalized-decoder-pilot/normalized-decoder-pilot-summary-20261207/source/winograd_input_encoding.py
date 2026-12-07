"""Quantize spatial tiles before exact fixed-integer Winograd transforms.

Scales are shared across one spatial tile and a physical K-channel group.
This deliberately coarse baseline makes integer additions legal without hidden
per-pixel rescaling. It does not yet implement a reusable quantized line buffer.
Torch execution and payload accounting are not target timing or SRAM traffic.
"""

from dataclasses import dataclass
from math import ceil

import torch
import torch.nn.functional as functional

from integer_winograd import IntegerWeights, multiply_encoded
from winograd_reference import inverse_outputs, transforms
from winograd_streaming import map_tiles


@dataclass(frozen=True)
class EncodedInputs:
    codes: torch.Tensor
    exponents: torch.Tensor
    source_exponents: torch.Tensor
    statistics: dict

    def reconstructed(self) -> torch.Tensor:
        planes, rows, channels = self.codes.shape
        groups = self.exponents.shape[-1]
        values = self.codes.float().reshape(planes, rows, groups, channels // groups)
        return torch.ldexp(values, self.exponents[..., None]).reshape(self.codes.shape)


def scale_exponents(maximum: torch.Tensor, bits: int) -> torch.Tensor:
    """Smallest POT scale containing the maximum, including exact boundaries."""
    if (not isinstance(bits, int) or not 2 <= bits <= 8
            or not torch.isfinite(maximum).all() or (maximum < 0).any()):
        raise ValueError("finite nonnegative maxima and symmetric width2..8 required")
    limit = (1 << (bits - 1)) - 1
    _, exponent = torch.frexp(maximum.float())
    exponent = exponent - (bits - 1)
    threshold = torch.ldexp(torch.full_like(maximum, limit, dtype=torch.float32), exponent)
    exponent = exponent + (maximum > threshold).to(torch.int32)
    return torch.where(maximum > 0, exponent, 0).to(torch.int32)


def _axis(values: torch.Tensor, tile: int) -> torch.Tensor:
    parts = values.unbind(-1)
    if tile == 2:
        a, b, c, d = parts
        result = (a - c, b + c, c - b, b - d)
    else:
        a, b, c, d, e, f = parts
        result = ((a << 2) - ((c << 2) + c) + e,
                  -(b << 2) - (c << 2) + d + e,
                  (b << 2) - (c << 2) - d + e,
                  -(b << 1) - c + (d << 1) + e,
                  (b << 1) - c - (d << 1) + e,
                  (b << 2) - ((d << 2) + d) + f)
    return torch.stack(result, -1)


def integer_transform(codes: torch.Tensor, tile: int) -> torch.Tensor:
    """Exact INT32 add/shift graph for the existing F2/F4 input matrices."""
    if (tile not in (2, 4) or codes.ndim != 4 or codes.dtype != torch.int8
            or codes.shape[-2:] != (tile + 2, tile + 2)):
        raise ValueError("INT8 [rows,channels,tile+2,tile+2] codes required")
    first = _axis(codes.to(torch.int32), tile)
    transformed = _axis(first.transpose(-1, -2), tile).transpose(-1, -2)
    return transformed.permute(2, 3, 0, 1).flatten(0, 1).contiguous()


def round_shift(values: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Signed integer POT division with ties-to-even, or exact left shift."""
    if values.dtype != torch.int32 or shift.dtype != torch.int32:
        raise ValueError("INT32 values and shifts required")
    if (shift.abs() > 15).any():
        raise ValueError("shift outside the bounded transform-code domain")
    right = shift.clamp_min(0)
    magnitude = values.abs()
    base = magnitude >> right
    remainder = magnitude & ((torch.ones_like(right) << right) - 1)
    half = torch.ones_like(right) << (right.clamp_min(1) - 1)
    increment = (right > 0) & ((remainder > half) | ((remainder == half) & ((base & 1) != 0)))
    rounded = torch.where(values < 0, -(base + increment), base + increment)
    return torch.where(shift < 0, values << (-shift).clamp_min(0), rounded)


def encode(tiles: torch.Tensor, *, tile: int = 2, source_bits: int = 8,
           operand_bits: int = 8, block: int = 256,
           source_group: int | None = None) -> EncodedInputs:
    source_group = block if source_group is None else source_group
    if (tile not in (2, 4) or tiles.ndim != 4 or min(tiles.shape) < 1
            or tiles.shape[-2:] != (tile + 2, tile + 2)
            or block not in (32, 128, 256) or source_bits not in (4, 8)
            or operand_bits not in (4, 8) or source_group < 1 or block % source_group
            or not torch.isfinite(tiles).all()):
        raise ValueError("finite spatial tiles, supported K and INT4/8 precisions required")
    rows, channels, extent, _ = tiles.shape
    padded_channels = ceil(channels / block) * block
    padded = functional.pad(tiles.float(), (0, 0, 0, 0, 0, padded_channels - channels))
    grouped = padded.reshape(rows, -1, source_group, extent, extent)
    maximum = grouped.abs().amax((-3, -2, -1))
    source_exponents = scale_exponents(maximum, source_bits)
    scales = torch.ldexp(torch.ones_like(maximum), source_exponents)
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("source scale outside finite positive FP32 domain")
    limit = (1 << (source_bits - 1)) - 1
    source_codes = (grouped / scales[..., None, None, None]).round().clamp(-limit, limit)
    source_codes = source_codes.to(torch.int8).reshape(rows, padded_channels, extent, extent)
    wide = integer_transform(source_codes, tile)
    planes = extent ** 2
    wide_groups = wide.reshape(planes, rows, -1, source_group)
    wide_maximum = wide_groups.abs().amax(-1)
    local_shifts = scale_exponents(wide_maximum, operand_bits)
    needed = source_exponents[None] + local_shifts
    # Empty subgroups must not force an exponent of zero on small nonzero data.
    needed = torch.where(wide_maximum > 0, needed, -10000)
    subgroups = block // source_group
    exponents = needed.reshape(planes, rows, -1, subgroups).amax(-1)
    nonempty = (wide_maximum > 0).reshape(planes, rows, -1, subgroups).any(-1)
    exponents = torch.where(nonempty, exponents, 0)
    shifts = exponents.repeat_interleave(subgroups, -1) - source_exponents[None]
    shifts = torch.where(wide_maximum > 0, shifts, 0)
    # |wide|<=12700 for the declared INT8 F2/F4 bases. Any right shift>=15
    # rounds to zero; nonempty left shifts cannot exceed six bits.
    shifts = shifts.clamp(-15, 15)
    operand_limit = (1 << (operand_bits - 1)) - 1
    codes = round_shift(wide_groups, shifts[..., None]).clamp(-operand_limit, operand_limit)
    levels, frequencies = torch.unique(shifts, return_counts=True)
    statistics = {
        "source_bits": source_bits, "operand_bits": operand_bits, "K": block,
        "source_group": source_group,
        "source_scale_scope": "one complete spatial tile and source-channel group",
        "source_groups": maximum.numel(), "operand_groups": exponents.numel(),
        "zero_source_groups": int((maximum == 0).sum()),
        "zero_operand_groups": int((~nonempty).sum()),
        "maximum_abs_integer_transform": int(wide.abs().max()),
        "tile_source_payload_bytes_padded": ceil(source_codes.numel() * source_bits / 8),
        "operand_payload_bytes_padded": ceil(codes.numel() * operand_bits / 8),
        "source_exponent_bytes_int16": source_exponents.numel() * 2,
        "operand_exponent_bytes_int16": exponents.numel() * 2,
        "requantization_shift_histogram": {str(int(k)): int(v) for k, v in zip(levels, frequencies)},
    }
    return EncodedInputs(codes.reshape(planes, rows, padded_channels).to(torch.int8),
                         exponents, source_exponents, statistics)


def convolution(values: torch.Tensor, weights: IntegerWeights, bias=None, *, tile: int = 2,
                source_bits: int = 8, operand_bits: int = 8, padding: int = 1,
                tile_batch: int = 64, source_group: int | None = None):
    """Execute the actual encoded operands through a bounded numerical oracle."""
    scheme = transforms(tile, dtype=torch.float32, device=values.device)
    current = None
    statistics = {
        "source_bits": source_bits, "operand_bits": operand_bits, "K": weights.block,
        "N": 128, "source_group": source_group or weights.block,
        "source_scale_scope": "one complete spatial tile and source-channel group",
        "source_groups": 0, "operand_groups": 0, "zero_source_groups": 0,
        "zero_operand_groups": 0, "maximum_abs_integer_transform": 0,
        "tile_source_payload_bytes_padded": 0, "operand_payload_bytes_padded": 0,
        "source_exponent_bytes_int16": 0, "operand_exponent_bytes_int16": 0,
        "integer_partial_vectors": 0, "requantization_shift_histogram": {},
    }

    def transform(spatial):
        nonlocal current
        current = encode(spatial, tile=tile, source_bits=source_bits,
                         operand_bits=operand_bits, block=weights.block, source_group=source_group)
        return current.reconstructed()

    def consume(transformed):
        if current is None or current.codes.shape != transformed.shape:
            raise ValueError("missing authoritative encoded input batch")
        products = multiply_encoded(current.codes, current.exponents, weights)
        for key in ("source_groups", "operand_groups", "zero_source_groups", "zero_operand_groups",
                    "tile_source_payload_bytes_padded", "operand_payload_bytes_padded",
                    "source_exponent_bytes_int16", "operand_exponent_bytes_int16"):
            statistics[key] += current.statistics[key]
        statistics["maximum_abs_integer_transform"] = max(
            statistics["maximum_abs_integer_transform"],
            current.statistics["maximum_abs_integer_transform"])
        for shift, count in current.statistics["requantization_shift_histogram"].items():
            histogram = statistics["requantization_shift_histogram"]
            histogram[shift] = histogram.get(shift, 0) + count
        statistics["integer_partial_vectors"] += (current.codes.shape[0] * current.codes.shape[1]
            * (current.codes.shape[2] // weights.block) * ceil(weights.codes.shape[-1] / 128))
        return inverse_outputs(products, scheme)

    result, layout = map_tiles(values, weights.codes.shape[-1], consume, bias, tile=tile,
                               padding=padding, tile_batch=tile_batch, source_transform=transform)
    return result, {**layout, **statistics}
