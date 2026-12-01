"""Lossy integer/POT cache frames with physically packed signed codes.

This research reference uses Torch integer operations. The native receiver
currently needs a temporary INT8/continuation carrier; its capacity is exposed
rather than counted as free hardware. The original source is not retained.
"""

from dataclasses import dataclass
from math import prod

import torch
import torch.nn.functional as functional

from continuation_codec import EncodedCells, pack, quantize
from continuation_grid import ProducerCells
from range_class_headers import RangeHeaders, pack12, unpack12


def pack_signed(values, bits):
    if (bits not in range(2, 9) or values.dtype != torch.int8 or values.ndim != 1
            or values.numel() < 1 or (values.int().abs() > (1 << (bits - 1)) - 1).any()):
        raise ValueError('flat nonempty symmetric signed codes and width2..8 required')
    offsets = torch.arange(values.numel(), device=values.device, dtype=torch.int64) * bits
    byte, shift = offsets // 8, (offsets % 8).int()
    word = (values.int() & ((1 << bits) - 1)) << shift
    # Fields do not overlap. Addition therefore implements bitwise assembly.
    buffer = torch.zeros((values.numel() * bits + 7) // 8 + 1, device=values.device, dtype=torch.int32)
    buffer.scatter_add_(0, byte, word & 255)
    buffer.scatter_add_(0, byte + 1, word >> 8)
    return buffer[:-1].to(torch.uint8)


def unpack_signed(packed, bits, count):
    if (bits not in range(2, 9) or packed.dtype != torch.uint8 or packed.ndim != 1
            or count < 1 or packed.numel() != (count * bits + 7) // 8):
        raise ValueError('complete packed signed fields and original count required')
    offsets = torch.arange(count, device=packed.device, dtype=torch.int64) * bits
    byte, shift = offsets // 8, (offsets % 8).int()
    padded = functional.pad(packed, (0, 1)).int()
    word = (padded[byte] | (padded[byte + 1] << 8)) >> shift
    unsigned = word & ((1 << bits) - 1)
    return ((unsigned ^ (1 << (bits - 1))) - (1 << (bits - 1))).to(torch.int8)


@dataclass(frozen=True)
class PackedFrame:
    codes: torch.Tensor
    headers: torch.Tensor
    shape: tuple
    group: int
    bits: int
    encoder_backend: str

    @property
    def payload_bytes(self):
        return self.codes.numel() + self.headers.numel()

    @property
    def native_carrier_bytes(self):
        count = prod(self.shape)
        return count + count // 8

    def native_carrier(self):
        channels = self.shape[1]
        q = unpack_signed(self.codes, self.bits, prod(self.shape)).int() << (8 - self.bits)
        lowbit = q & (-q)
        # This carrier represents the approximate integer/POT tensor exactly.
        side = pack((q & (lowbit << 1)) != 0).reshape(-1, channels // 8)
        return ProducerCells(q.to(torch.int8).reshape(-1, channels), side, self.headers,
                             self.shape, self.group, self.encoder_backend)


def compress(frame, bits, *, preserve_original_rounding=True):
    """Quantize once at cache birth; retain the exact source on exponent overflow.

    The range header describes the approximate cached tensor, not the original
    values. The continuation sidecar is unnecessary for an exact integer/POT
    tensor. Width8 preserves the existing source9 contract by default; an
    explicit false preserve_original_rounding provides the ordinary INT8-cache
    control, with no future rounding information about the original source.
    """
    if bits not in range(2, 9) or not isinstance(frame, ProducerCells) or frame.continuation is None:
        raise ValueError('continuation source frame and cache width2..8 required')
    if bits == 8 and preserve_original_rounding:
        return frame
    count = prod(frame.shape)
    cells = EncodedCells(frame.codes.reshape(1, count), frame.continuation.reshape(1, count // 8),
                         RangeHeaders(frame.headers.reshape(1, -1), count // frame.group), frame.group)
    q, exponent = quantize(cells, bits, block=frame.group)
    maximum = q.int().reshape(-1, frame.group).abs().amax(-1)
    floor = exponent.flatten() + bits - 2
    active = maximum > 0
    # Rare BF16 endpoint rounding can produce an unrepresentable power2^128.
    # Keep the original frame rather than silently overflow a class12 header.
    if ((floor[active] > 127) | (floor[active] < -133)).any():
        return frame
    mantissa = maximum << (9 - bits)
    lookup = torch.tensor([max(1, value).bit_length() - 1 for value in range(257)],
                          device=q.device, dtype=torch.int32)
    region = 7 - lookup[(256 - mantissa).long()]
    headers = torch.where(active, ((floor + 134) << 3) | region, 0)
    return PackedFrame(pack_signed(q.flatten(), bits), pack12(headers), frame.shape,
                       frame.group, bits, frame.encoder_backend)
