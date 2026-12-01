"""Packed BF16 range classes preserving containing symmetric POT scales2..8.

This is a sufficient statistic for the declared scale family, not a way to
recover the original maximum or arbitrary scales. Integer maximum of whole
cell headers preserves receiver scale selection. Subnormal BF16 is supported.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional


def classes(maximum):
    if (maximum.dtype != torch.bfloat16 or maximum.ndim < 1 or min(maximum.shape) < 1
            or not torch.isfinite(maximum).all() or (maximum < 0).any()):
        raise ValueError("finite nonnegative BF16 cell maxima required")
    raw = maximum.contiguous().view(torch.int16).to(torch.int32) & 32767
    field, fraction = raw >> 7, raw & 127
    floor_log = torch.tensor([max(1, value).bit_length() - 1 for value in range(257)],
                             dtype=torch.int32, device=maximum.device)
    leading = floor_log[fraction.long()]
    exponent = torch.where(field > 0, field - 127, leading - 133)
    mantissa = torch.where(field > 0, 128 + fraction, fraction << (7 - leading))
    region = 7 - floor_log[(256 - mantissa).long()]
    return torch.where(raw > 0, ((exponent + 134) << 3) | region, 0)


def exponents(headers, bits):
    if (not isinstance(bits, int) or not 2 <= bits <= 8 or headers.dtype != torch.int32
            or (headers < 0).any() or (headers > 2095).any()
            or ((headers > 0) & ((headers >> 3) == 0)).any()):
        raise ValueError("valid integer range classes and symmetric width2..8 required")
    exponent, region = (headers >> 3) - 134, headers & 7
    result = exponent - (bits - 2) + (region >= bits - 1).int()
    return torch.where(headers > 0, result, 0)


def pack12(headers):
    exponents(headers, 8)
    headers = functional.pad(headers, (0, headers.shape[-1] % 2))
    pairs = headers.reshape(*headers.shape[:-1], -1, 2)
    word = pairs[..., 0] | (pairs[..., 1] << 12)
    return torch.stack((word & 255, (word >> 8) & 255, word >> 16), -1).flatten(-2).to(torch.uint8)


def unpack12(packed, count):
    if (packed.dtype != torch.uint8 or packed.ndim < 1 or packed.shape[-1] % 3
            or not isinstance(count, int) or count < 1 or (count + 1) // 2 * 3 != packed.shape[-1]):
        raise ValueError("complete three-byte header pairs and original cell count required")
    parts = packed.int().reshape(*packed.shape[:-1], -1, 3)
    word = parts[..., 0] | (parts[..., 1] << 8) | (parts[..., 2] << 16)
    headers = torch.stack((word & 4095, word >> 12), -1).flatten(-2)
    if count % 2 and headers[..., -1].ne(0).any():
        raise ValueError("odd header padding must be zero")
    result = headers[..., :count]
    exponents(result, 8)
    return result


def gather12(packed, indices, count):
    """Read selected global cells without expanding every packed header."""
    if (packed.dtype != torch.uint8 or packed.ndim != 1 or indices.dtype != torch.int64
            or indices.device != packed.device or count < 1
            or (count + 1) // 2 * 3 != packed.numel()
            or (indices < -1).any() or (indices >= count).any()):
        raise ValueError("flat packed headers and valid cell indices or zero sentinel-1 required")
    safe = indices.clamp_min(0)
    offset = 3 * (safe // 2)
    word = packed[offset].int() | (packed[offset + 1].int() << 8) | (packed[offset + 2].int() << 16)
    selected = (word >> ((safe & 1) * 12).to(torch.int32)) & 4095
    result = torch.where(indices >= 0, selected, 0)
    exponents(result, 8)
    return result


@dataclass(frozen=True)
class RangeHeaders:
    packed: torch.Tensor
    count: int

    @property
    def payload_bytes(self):
        return self.packed.numel()

    @property
    def active(self):
        return unpack12(self.packed, self.count) > 0

    def exponents(self, bits, *, grouping=1):
        headers = unpack12(self.packed, self.count)
        if not isinstance(grouping, int) or grouping < 1 or self.count % grouping:
            raise ValueError("receiver groups must contain complete source headers")
        combined = headers.reshape(*headers.shape[:-1], -1, grouping).amax(-1)
        return exponents(combined, bits)


def encode(maximum):
    return RangeHeaders(pack12(classes(maximum)), maximum.shape[-1])
