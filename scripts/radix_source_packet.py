"""Exact low-byte plus bitmap/high-byte source vectors, no scale changes.

Source vectors fit [-511,511], covering F2 transforms and post-transform10bit.
Header tag0 omits all-zero
vectors, tag1 stores a low-only vector, tag2 adds a little-bit-order high mask
and nonzero high bytes. Tag3 is a strong fixed10bit comparison. Directory,
alignment and bank filling are separate.
"""

import struct

import numpy as np


HEADER = struct.Struct("<BHH")


def encode(vector, *, format="radix"):
    if (
        vector.dtype != np.int32
        or vector.ndim != 1
        or not 1 <= len(vector) <= 256
        or np.abs(vector.astype(np.int64)).max(initial=0) > 511
        or format not in ("radix", "fixed10")
    ):
        raise ValueError("one bounded INT32 F2 vector required")
    if format == "fixed10":
        if not np.any(vector):
            return HEADER.pack(0, len(vector), 0)
        bits = ((vector[:, None] & 1023) >> np.arange(10, dtype=np.int32)) & 1
        return (
            HEADER.pack(3, len(vector), 0)
            + np.packbits(bits.ravel(), bitorder="little").tobytes()
        )
    high = np.where(np.abs(vector) > 127, (vector + 64) // 128, 0)
    low = (vector - 128 * high).astype(np.int8)
    nonzero = high != 0
    count = int(nonzero.sum())
    tag = 2 if count else int(np.any(low))
    header = HEADER.pack(tag, len(vector), count)
    if tag == 0:
        return header
    body = low.tobytes()
    if tag == 2:
        body += (
            np.packbits(nonzero, bitorder="little").tobytes()
            + high[nonzero].astype(np.int8).tobytes()
        )
    return header + body


def decode(payload):
    if len(payload) < HEADER.size:
        raise ValueError("truncated source packet")
    tag, width, count = HEADER.unpack_from(payload)
    if tag not in (0, 1, 2, 3) or not 1 <= width <= 256 or count > width:
        raise ValueError("invalid source header")
    body = memoryview(payload)[HEADER.size :]
    if tag == 3:
        if count or len(body) != (width * 10 + 7) // 8:
            raise ValueError("invalid fixed10 source length")
        bits = np.unpackbits(np.frombuffer(body, np.uint8), bitorder="little")
        if bits[width * 10 :].any():
            raise ValueError("invalid fixed10 tail")
        unsigned = (
            bits[: width * 10].reshape(width, 10).astype(np.int32)
            * (1 << np.arange(10, dtype=np.int32))
        ).sum(-1, dtype=np.int32)
        result = np.where(unsigned & 512, unsigned - 1024, unsigned).astype(np.int32)
        if np.abs(result).max(initial=0) > 511 or not np.any(result):
            raise ValueError("noncanonical fixed10 source")
        return result
    low = np.zeros(width, np.int8)
    high = np.zeros(width, np.int8)
    if tag == 0:
        if count or len(body):
            raise ValueError("invalid zero source")
    else:
        maskbytes = (width + 7) // 8 if tag == 2 else 0
        if (
            len(body) != width + maskbytes + count
            or (tag == 1 and count)
            or (tag == 2 and not count)
        ):
            raise ValueError("invalid source length")
        low[:] = np.frombuffer(body[:width], np.int8)
        if np.any(low == -128):
            raise ValueError("invalid symmetric low digit")
        if tag == 1 and not np.any(low):
            raise ValueError("noncanonical zero source")
        if tag == 2:
            bits = np.unpackbits(
                np.frombuffer(body[width : width + maskbytes], np.uint8),
                bitorder="little",
            )
            if bits[width:].any() or int(bits.sum()) != count:
                raise ValueError("invalid high mask")
            values = np.frombuffer(body[width + maskbytes :], np.int8)
            if (
                np.any(values == 0)
                or np.abs(values.astype(np.int16)).max(initial=0) > 4
            ):
                raise ValueError("invalid high digit")
            high[bits[:width].astype(bool)] = values
    result = low.astype(np.int32) + 128 * high.astype(np.int32)
    expected_high = np.where(np.abs(result) > 127, (result + 64) // 128, 0)
    if np.abs(result).max(initial=0) > 511 or not np.array_equal(
        expected_high, high.astype(np.int32)
    ):
        raise ValueError("noncanonical source decomposition")
    return result
