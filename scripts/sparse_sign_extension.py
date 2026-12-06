"""Bounded integer/packet reference; no target timing or energy model.

Codes are in [-255, 255], excluding the signed-nine-bit endpoint -256.
Only overflow locations are stored: the correction sign follows the LOW byte.
Product repair uses an eight-bit upper-byte addition, then signed-I16 decode.
The NumPy arrays are offline reference scratch, not proposed PE storage.
"""

from dataclasses import dataclass
import struct

import numpy as np


MAX_DEGREE = 8


@dataclass(frozen=True)
class Packet:
    low: bytes
    header: bytes


def pack(codes: np.ndarray, step: np.float32) -> Packet:
    """Use K LOW bytes and a little-endian FP32/count/sorted-index header."""
    if (
        codes.dtype != np.int32
        or codes.ndim != 1
        or not 1 <= codes.size <= 256
        or np.any((codes < -255) | (codes > 255))
        or not isinstance(step, np.float32)
        or not np.isfinite(step)
        or step < np.finfo(np.float32).tiny
    ):
        raise ValueError("bounded I32 row and positive normal FP32 step required")
    high = (codes + 128) // 256
    positions = np.flatnonzero(high)
    if len(positions) > MAX_DEGREE:
        raise ValueError("overflow degree exceeds the packet contract")
    low = (codes - 256 * high).astype(np.int8)
    return Packet(
        low.tobytes(),
        struct.pack("<fB", float(step), len(positions))
        + positions.astype(np.uint8).tobytes(),
    )


def unpack(packet: Packet) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """Consume sorted indices in one forward scan, with at most eight indices."""
    if not 1 <= len(packet.low) <= 256 or len(packet.header) < 5:
        raise ValueError("invalid LOW/header length")
    value, degree = struct.unpack_from("<fB", packet.header)
    step = np.float32(value)
    if (
        degree > MAX_DEGREE
        or len(packet.header) != 5 + degree
        or not np.isfinite(step)
        or step < np.finfo(np.float32).tiny
    ):
        raise ValueError("invalid scale, degree or header length")
    positions = packet.header[5:]
    if any(p >= len(packet.low) for p in positions) or any(
        a >= b for a, b in zip(positions, positions[1:])
    ):
        raise ValueError("overflow indices must be sorted, unique and in range")
    low = np.frombuffer(packet.low, dtype=np.int8)
    flags = np.zeros(len(low), np.bool_)
    cursor = 0
    for k in range(len(low)):
        if cursor < degree and k == positions[cursor]:
            if low[k] == 0:
                raise ValueError("a zero LOW with overflow encodes excluded +/-256")
            flags[k] = True
            cursor += 1
    assert cursor == degree
    return low, flags, step


def restore_codes(low: np.ndarray, flags: np.ndarray) -> np.ndarray:
    if low.dtype != np.int8 or flags.dtype != np.bool_ or low.shape != flags.shape:
        raise ValueError("matching signed-I8 LOW and boolean overflow required")
    if np.any(flags & (low == 0)):
        raise ValueError("overflow with zero LOW is outside [-255, 255]")
    high = np.where(flags, np.where(low < 0, 1, -1), 0).astype(np.int32)
    return low.astype(np.int32) + 256 * high


def repair_products(low: np.ndarray, flags: np.ndarray, weight: np.ndarray):
    """Broadcast inputs; modify only the upper byte of the signed-I8 product."""
    if low.dtype != np.int8 or weight.dtype != np.int8 or flags.dtype != np.bool_:
        raise ValueError("signed-I8 operands and boolean overflow required")
    if np.any(flags & (low == 0)):
        raise ValueError("overflow with zero LOW is outside the format")
    base = np.multiply(low, weight, dtype=np.int32)
    upper = (base >> 8) & 255
    correction = np.where(
        flags, np.where(low < 0, weight.astype(np.int32), -weight.astype(np.int32)), 0
    )
    encoded = (((upper + correction) & 255) << 8) | (base & 255)
    return encoded.astype(np.uint16).view(np.int16)


def multiply(low: np.ndarray, flags: np.ndarray, weight: np.ndarray):
    """Execute all repaired products in bounded offline row/N128 blocks."""
    if (
        low.dtype != np.int8
        or flags.dtype != np.bool_
        or weight.dtype != np.int8
        or low.shape != flags.shape
        or low.ndim != 3
        or weight.ndim != 3
        or min(*low.shape, *weight.shape) < 1
        or low.shape[0] != weight.shape[0]
        or not 1 <= low.shape[2] == weight.shape[1] <= 256
    ):
        raise ValueError("matching plane/row/K operands and K256 weights required")
    output = np.empty((low.shape[0], low.shape[1], weight.shape[2]), np.int32)
    for plane in range(low.shape[0]):
        for row in range(0, low.shape[1], 8):
            left = low[plane, row : row + 8, :, None]
            mask = flags[plane, row : row + 8, :, None]
            for col in range(0, weight.shape[2], 128):
                products = repair_products(
                    left, mask, weight[plane, None, :, col : col + 128]
                )
                output[plane, row : row + 8, col : col + 128] = products.sum(
                    axis=1, dtype=np.int32
                )
    return output
