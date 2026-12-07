"""Canonical little-endian bit streams for bounded unsigned integer words."""

import numpy as np


def pack(values, width):
    values = np.asarray(values)
    if (
        type(width) is not int
        or not 1 <= width <= 16
        or values.ndim != 1
        or not np.issubdtype(values.dtype, np.integer)
        or np.any(values < 0)
        or np.any(values >= 1 << width)
    ):
        raise ValueError("one-dimensional unsigned words and width1..16 required")
    bits = (values.astype(np.uint32)[:, None] >> np.arange(width, dtype=np.uint32)) & 1
    return np.packbits(bits.astype(np.uint8).ravel(), bitorder="little").tobytes()


def unpack(payload, count, width):
    if (
        type(count) is not int
        or count < 0
        or type(width) is not int
        or not 1 <= width <= 16
        or len(payload) != (count * width + 7) // 8
    ):
        raise ValueError("canonical payload length and width1..16 required")
    used = count * width % 8
    if used and payload[-1] >> used:
        raise ValueError("unused trailing bits must be zero")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="little")
    fields = bits[: count * width].reshape(count, width).astype(np.uint32)
    return (fields << np.arange(width, dtype=np.uint32)).sum(1, dtype=np.uint32)
