"""BF16 source cells with INT8 codes and one future-rounding bit per value.

This reference carries known rounding information, not a new arithmetic
principle. It reproduces direct ties-to-even rounding on any coarser binary
grid. Whole-cell regrouping retains the original maximum in BF16 headers.
It does not recover the original BF16 value for arbitrary vector consumers.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from winograd_input_encoding import scale_exponents
from range_class_headers import RangeHeaders, encode as encode_range_headers


@dataclass(frozen=True)
class MaximumHeaders:
    maximum: torch.Tensor

    @property
    def active(self):
        return self.maximum > 0

    @property
    def payload_bytes(self):
        return 2 * self.maximum.numel()

    def exponents(self, bits, *, grouping=1):
        if not isinstance(grouping, int) or grouping < 1 or self.maximum.shape[-1] % grouping:
            raise ValueError("receiver groups must contain complete source headers")
        maximum = self.maximum.reshape(*self.maximum.shape[:-1], -1, grouping).amax(-1)
        return scale_exponents(maximum, bits)


@dataclass(frozen=True)
class EncodedCells:
    codes: torch.Tensor
    continuation: torch.Tensor | None
    headers: MaximumHeaders | RangeHeaders
    group: int

    @property
    def payload_bytes(self):
        side_bytes = 0 if self.continuation is None else self.continuation.numel()
        return self.codes.numel() + side_bytes + self.headers.payload_bytes


def pack(bits):
    bits = functional.pad(bits, (0, (-bits.shape[-1]) % 8))
    powers = 1 << torch.arange(8, device=bits.device, dtype=torch.int32)
    return (bits.reshape(*bits.shape[:-1], -1, 8).int() * powers).sum(-1).to(torch.uint8)


def unpack(packed, width):
    shifts = torch.arange(8, device=packed.device, dtype=torch.int32)
    bits = (packed[..., None].int() >> shifts) & 1
    return bits.flatten(-2)[..., :width].bool()


def encode(values, *, group=32, with_continuation=True, header_format="bf16"):
    if (values.dtype != torch.bfloat16 or values.ndim < 1 or min(values.shape) < 1
            or not isinstance(group, int) or group < 1 or values.shape[-1] % group
            or not torch.isfinite(values).all() or header_format not in ("bf16", "class12")):
        raise ValueError("finite BF16 values and aligned positive source cells required")
    maximum = values.reshape(*values.shape[:-1], -1, group).abs().amax(-1)
    headers = MaximumHeaders(maximum) if header_format == "bf16" else encode_range_headers(maximum)
    exponent = headers.exponents(8).repeat_interleave(group, -1)
    # FP64 is the oracle for original binary values, including BF16 extremes.
    scale = torch.ldexp(torch.ones_like(values, dtype=torch.float64), exponent)
    normalized = values.double() / scale
    q = normalized.round().to(torch.int32)
    if (q.abs() > 127).any():
        raise ValueError("containing source scale failed")
    if not with_continuation:
        return EncodedCells(q.to(torch.int8), None, headers, group)
    lowbit = q & (-q)
    # q is halfway for only d=v2(abs(q))+1. At that unique coarse grid,
    # floor(q/2**d) is odd exactly when the next higher bit is set.
    tie_up = (q & (lowbit << 1)) != 0
    residual = normalized - q.double()
    continuation = (residual > 0) | ((residual == 0) & tie_up)
    return EncodedCells(q.to(torch.int8), pack(continuation), headers, group)


def recode(cells, exponents, *, block=256):
    codes = cells.codes
    if (block < cells.group or block % cells.group or codes.shape[-1] % block
            or exponents.shape != (*codes.shape[:-1], codes.shape[-1] // block)
            or exponents.dtype != torch.int32 or exponents.device != codes.device
            or (exponents.abs() > 1000).any()):
        raise ValueError("aligned receiver blocks with bounded binary exponents required")
    fine = cells.headers.exponents(8)
    coarse = exponents.repeat_interleave(block // cells.group, -1)
    active = cells.headers.active
    if ((coarse < fine) & active).any():
        raise ValueError("original values cannot be recovered on a finer grid")
    shift = torch.where(active, coarse - fine, 0).repeat_interleave(cells.group, -1).clamp(0, 8)
    q = codes.to(torch.int32)
    base = q >> shift
    remainder = q - (base << shift)
    half = torch.ones_like(shift) << (shift.clamp_min(1) - 1)
    side = (base & 1) != 0 if cells.continuation is None else unpack(cells.continuation, codes.shape[-1])
    increment = (shift > 0) & ((remainder > half) | ((remainder == half) & side))
    return (base + increment).to(torch.int8)


def quantize(cells, bits, *, block=256):
    if block < cells.group or block % cells.group or cells.codes.shape[-1] % block:
        raise ValueError("receiver groups must contain complete source cells")
    exponent = cells.headers.exponents(bits, grouping=block // cells.group)
    codes = recode(cells, exponent, block=block)
    if (codes.to(torch.int32).abs() > (1 << (bits - 1)) - 1).any():
        raise ValueError("receiver code outside the requested symmetric range")
    return codes, exponent
