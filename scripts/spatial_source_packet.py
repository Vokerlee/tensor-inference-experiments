"""Reference G-major spatial packets; no engine performance claims.

External geometry supplies rows and channels. Each packet stores a 64B-aligned
two-bit row-mode header followed by independently 64B-aligned K256 strips.
A strip contains int16 effective exponents, then little-endian signed row codes
without per-row burst padding. A separate uint32 packet directory allows the
receiver to visit one K group across many spatial packets, retaining RHS order.
Packing is a Python format oracle, not proposed hardware encoder timing.
"""

from dataclasses import dataclass

import numpy as np


WIDTHS = np.array([0, 4, 6, 8], np.uint8)


def align64(value):
    return (int(value) + 63) // 64 * 64


def check_widths(widths, rows):
    widths = np.asarray(widths)
    if widths.shape != (rows,) or not np.isin(widths, WIDTHS).all():
        raise ValueError("one0/4/6/8 width for each spatial row required")
    return widths.astype(np.uint8)


@dataclass(frozen=True)
class PacketLayout:
    rows: int
    channels: int

    def __post_init__(self):
        if (
            not isinstance(self.rows, int)
            or not 1 <= self.rows <= 64
            or not isinstance(self.channels, int)
            or self.channels < 1
        ):
            raise ValueError("one to64 rows and positive integer channels required")

    @property
    def groups(self):
        return (self.channels + 255) // 256

    def group_length(self, group):
        if not 0 <= group < self.groups:
            raise ValueError("K group outside source geometry")
        return min(256, self.channels - 256 * group)

    def group_bytes(self, widths, group):
        widths = check_widths(widths, self.rows)
        length = self.group_length(group)
        return align64(
            2 * np.count_nonzero(widths)
            + sum((int(width) * length + 7) // 8 for width in widths if width)
        )

    def group_offset(self, widths, group):
        self.group_length(group)
        return 64 + group * self.group_bytes(widths, 0)

    def packet_bytes(self, widths):
        return (
            64
            + (self.groups - 1) * self.group_bytes(widths, 0)
            + self.group_bytes(widths, self.groups - 1)
        )


def coarse_codes(fine, width):
    """Integer floor/remainder RNE; asymmetric signed4/6 clipping."""
    if width not in (4, 6, 8):
        raise ValueError("retained row requires width4/6/8")
    values = np.asarray(fine, dtype=np.int16)
    if np.any((values < -127) | (values > 127)):
        raise ValueError("symmetric fine8 codes required")
    shift = 8 - width
    step = 1 << shift
    lower = values // step
    remainder = values - lower * step
    lower = lower + (
        (remainder * 2 > step) | ((remainder * 2 == step) & ((lower & 1) != 0))
    )
    return np.clip(lower, -(1 << (width - 1)), (1 << (width - 1)) - 1).astype(np.int8)


def pack_signed(codes, width):
    unsigned = codes.astype(np.int16) & ((1 << width) - 1)
    bits = ((unsigned[:, None] >> np.arange(width)) & 1).astype(np.uint8)
    return np.packbits(bits.ravel(), bitorder="little").tobytes()


def unpack_signed(payload, length, width):
    bits = np.unpackbits(np.frombuffer(payload, np.uint8), bitorder="little")
    if np.any(bits[length * width :]):
        raise ValueError("nonzero unused row bits")
    values = bits[: length * width].reshape(length, width) @ (
        1 << np.arange(width, dtype=np.int16)
    )
    return np.where(values & (1 << (width - 1)), values - (1 << width), values).astype(
        np.int8
    )


def pack(layout, fine_codes, fine_exponents, widths):
    widths = check_widths(widths, layout.rows)
    codes, exponents = np.asarray(fine_codes), np.asarray(fine_exponents)
    if (
        codes.dtype != np.int8
        or codes.shape != (layout.rows, layout.channels)
        or np.any(codes == -128)
        or exponents.dtype != np.int16
        or exponents.shape != (layout.rows, layout.groups)
    ):
        raise ValueError("fine8 signed codes and int16 per-row/K256 exponents required")
    output = bytearray(layout.packet_bytes(widths))
    for row, width in enumerate(widths):
        mode = int(np.flatnonzero(WIDTHS == width)[0])
        output[row // 4] |= mode << (2 * (row % 4))
    active = np.flatnonzero(widths)
    for group in range(layout.groups):
        start = layout.group_offset(widths, group)
        effective = exponents[active, group].astype(np.int32) + 8 - widths[active]
        if np.any((effective < -32768) | (effective > 32767)):
            raise ValueError("effective exponent outside int16 representation")
        encoded = effective.astype("<i2").tobytes()
        output[start : start + len(encoded)] = encoded
        cursor = start + len(encoded)
        length = layout.group_length(group)
        for row in active:
            width = int(widths[row])
            code = coarse_codes(codes[row, group * 256 : group * 256 + length], width)
            encoded = pack_signed(code, width)
            output[cursor : cursor + len(encoded)] = encoded
            cursor += len(encoded)
    return bytes(output)


def read_modes(layout, payload):
    if len(payload) < 64:
        raise ValueError("truncated packet header")
    header = np.frombuffer(payload[:64], np.uint8)
    modes = (
        header[np.arange(layout.rows) // 4] >> (2 * (np.arange(layout.rows) % 4))
    ) & 3
    # All unused header bits/bytes have a canonical zero encoding.
    bits = np.unpackbits(header, bitorder="little")
    if np.any(bits[2 * layout.rows :]):
        raise ValueError("nonzero header padding")
    widths = WIDTHS[modes]
    if len(payload) != layout.packet_bytes(widths):
        raise ValueError("packet byte length inconsistent with geometry/modes")
    return widths


def read_group(layout, payload, group):
    widths = read_modes(layout, payload)
    active = np.flatnonzero(widths)
    length = layout.group_length(group)
    start = layout.group_offset(widths, group)
    exponents = np.frombuffer(payload[start : start + 2 * len(active)], "<i2").copy()
    cursor = start + 2 * len(active)
    values = np.empty((len(active), length), np.int8)
    for index, row in enumerate(active):
        width = int(widths[row])
        size = (length * width + 7) // 8
        values[index] = unpack_signed(payload[cursor : cursor + size], length, width)
        cursor += size
    if any(payload[cursor : start + layout.group_bytes(widths, group)]):
        raise ValueError("nonzero strip padding")
    return active, values, exponents


def directory(packet_lengths):
    """Little-endian byte offsets plus end sentinel, without payload duplication."""
    offsets = [0]
    for length in packet_lengths:
        if not isinstance(length, (int, np.integer)) or length < 64 or length % 64:
            raise ValueError("complete aligned spatial packet lengths required")
        offsets.append(offsets[-1] + int(length))
        if offsets[-1] > np.iinfo(np.uint32).max:
            raise OverflowError("packet arena exceeds uint32 byte addressing")
    return np.array(offsets, dtype="<u4").tobytes()
