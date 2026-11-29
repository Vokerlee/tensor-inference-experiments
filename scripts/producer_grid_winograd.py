"""Bounded integer reconciliation of independently scaled producer cells.

Working widths describe a proposed shift/add datapath. Torch/INT64 checks are
oracle instrumentation; they are not deployed observer or timing costs.
"""

from dataclasses import dataclass
from math import floor, log2

import torch
import torch.nn.functional as functional

from producer_grid import GridWindows
from winograd_input_encoding import _axis, scale_exponents


@dataclass(frozen=True)
class EncodedWindows:
    codes: torch.Tensor
    exponents: torch.Tensor
    working_exponents: torch.Tensor
    statistics: dict

    def reconstructed(self) -> torch.Tensor:
        planes, rows, channels = self.codes.shape
        groups = self.exponents.shape[-1]
        values = self.codes.float().reshape(planes, rows, groups, channels // groups)
        return torch.ldexp(values, self.exponents[..., None]).reshape(self.codes.shape)


def shift_round(values: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Signed ties-to-even division or exact multiplication, checked in INT64."""
    if (values.dtype != torch.int32 or shift.dtype != torch.int32
            or (shift.abs() > 30).any()):
        raise ValueError("INT32 values and shifts within [-30,30] required")
    values = values.to(torch.int64)
    right = shift.clamp_min(0)
    magnitude = values.abs()
    base = magnitude >> right
    remainder = magnitude - (base << right)
    half = torch.ones_like(right, dtype=torch.int64) << (right.clamp_min(1) - 1)
    increment = (right > 0) & ((remainder > half) | ((remainder == half) & ((base & 1) != 0)))
    rounded = torch.where(values < 0, -(base + increment), base + increment)
    result = torch.where(shift < 0, values << (-shift).clamp_min(0), rounded)
    if ((result < -(1 << 31)) | (result >= (1 << 31))).any():
        raise ValueError("shift result exceeds signed INT32")
    return result.to(torch.int32)


def reconcile(windows: GridWindows, *, tile: int = 2,
              working_bits: int = 16) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Use exact left-shift headroom; round only scales below the working grid."""
    codes, exponents = windows.codes, windows.exponents
    if (tile not in (2, 4) or working_bits not in (16, 24)
            or codes.dtype != torch.int8 or codes.ndim != 4 or min(codes.shape) < 1
            or windows.group not in (32, 128, 256) or codes.shape[1] % windows.group
            or codes.shape[-2:] != (tile + 2, tile + 2)
            or exponents.dtype != torch.int32 or exponents.device != codes.device
            or exponents.shape != (codes.shape[0], codes.shape[1] // windows.group,
                                    tile + 2, tile + 2) or (codes == -128).any()
            or (exponents.abs() > 1000).any()):
        raise ValueError("compatible symmetric codes, bounded exponents and working width required")
    growth = 4 if tile == 2 else 100
    headroom = floor(log2(((1 << (working_bits - 1)) - 1) / (growth * 127)))
    grouped = codes.reshape(codes.shape[0], -1, windows.group, tile + 2, tile + 2)
    active = grouped.ne(0).any(2)
    minimum = torch.where(active, exponents, 10000).amin((-2, -1))
    maximum = torch.where(active, exponents, -10000).amax((-2, -1))
    working = torch.maximum(minimum, maximum - headroom)
    working = torch.where(active.any((-2, -1)), working, 0)
    shifts = working[..., None, None] - exponents
    shifts = torch.where(active, shifts, 0)
    # INT8 source values shifted right by30 or more round to zero exactly.
    aligned = shift_round(grouped.to(torch.int32), shifts[:, :, None].clamp(-30, 30))
    changed = (torch.ldexp(aligned.double(), working[:, :, None, None, None])
               != torch.ldexp(grouped.double(), exponents[:, :, None]))
    statistics = {
        "working_bits": working_bits, "exact_left_shift_headroom": headroom,
        "aligned_source_values": codes.numel(),
        "source_values_changed_by_alignment": int(changed.sum()),
        "source_positions_requiring_right_shift": int(((shifts > 0) & active).sum()),
        "maximum_source_scale_spread": int(torch.where(active.any((-2, -1)),
                                                        maximum - minimum, 0).max()),
    }
    return aligned.reshape(codes.shape), working, statistics


def encode(windows: GridWindows, *, tile: int = 2, working_bits: int = 16,
           block: int = 256, bits: int = 8) -> EncodedWindows:
    """Return one authoritative INT4/8 scale per physical K operand group."""
    if block not in (128, 256) or block % windows.group or bits not in (4, 8):
        raise ValueError("supported K containing complete source groups and INT4/8 required")
    aligned, working, statistics = reconcile(windows, tile=tile, working_bits=working_bits)
    wide = _axis(_axis(aligned, tile).transpose(-1, -2), tile).transpose(-1, -2)
    limit = (1 << (working_bits - 1)) - 1
    if (wide.abs() > limit).any():
        raise ValueError("integer transform exceeds declared working width")
    rows, channels, extent, _ = wide.shape
    wide = wide.permute(2, 3, 0, 1).flatten(0, 1).contiguous()
    wide = functional.pad(wide, (0, (-channels) % block))
    groups = wide.reshape(extent ** 2, rows, -1, windows.group)
    maximum = groups.abs().amax(-1)
    working = functional.pad(working, (0, groups.shape[2] - working.shape[-1]))
    needed = working[None] + scale_exponents(maximum, bits)
    needed = torch.where(maximum > 0, needed, -10000)
    subgroups = block // windows.group
    exponents = needed.reshape(extent ** 2, rows, -1, subgroups).amax(-1)
    active = (maximum > 0).reshape(extent ** 2, rows, -1, subgroups).any(-1)
    exponents = torch.where(active, exponents, 0)
    shifts = exponents.repeat_interleave(subgroups, -1) - working[None]
    shifts = torch.where(maximum > 0, shifts, 0)
    # The widest declared transform is24 bits: right shifts>=30 yield zero.
    codes = shift_round(groups, shifts[..., None].clamp(-30, 30))
    operand_limit = (1 << (bits - 1)) - 1
    if (codes.abs() > operand_limit).any():
        raise ValueError("requantized code exceeds declared operand width")
    statistics.update({
        "K": block, "operand_bits": bits, "operand_groups": exponents.numel(),
        "zero_operand_groups": int((~active).sum()),
        "operand_payload_bytes_padded": (codes.numel() * bits + 7) // 8,
        "operand_exponent_bytes_int16": exponents.numel() * 2,
        "maximum_abs_integer_transform": int(wide.abs().max()),
    })
    return EncodedWindows(codes.reshape(wide.shape).to(torch.int8), exponents,
                          working, statistics)
