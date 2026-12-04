"""Sequential lossless INT16/INT24 partial-vector oracle with POT exponents.

Each vector carries one exponent and a zero/16/24-bit tag. No random-access
index, checksum, physical encoder, port throughput or energy is implemented.
Decoding the integer and exponent is separate from rescale/accumulation order.
"""

import struct

import numpy as np


HEADER = struct.Struct("<4sIH")
EXPONENT = struct.Struct("<h")
MAGIC = b"IPS1"


def widths(partials):
    """Lossless container class; INT24 is the fixed-width comparison baseline."""
    if (
        not isinstance(partials, np.ndarray)
        or partials.dtype != np.int32
        or partials.ndim != 2
        or min(partials.shape) < 1
        or (partials < -(1 << 23)).any()
        or (partials >= 1 << 23).any()
    ):
        raise ValueError("nonempty INT32 vector rows within signed INT24 required")
    narrow = ((partials >= -(1 << 15)) & (partials < 1 << 15)).all(axis=1)
    return np.where((partials == 0).all(axis=1), 0, np.where(narrow, 16, 24)).astype(
        np.uint8
    )


def encode(partials, exponents):
    """Serialize complete vectors; the exponent must be common to all lanes."""
    classes = widths(partials)
    vectors, lanes = partials.shape
    if (
        vectors >= 1 << 32
        or lanes >= 1 << 16
        or not isinstance(exponents, np.ndarray)
        or exponents.dtype != np.int16
        or exponents.shape != (vectors,)
    ):
        raise ValueError(
            "bounded vector geometry and one INT16 exponent per row required"
        )
    payload = bytearray(HEADER.pack(MAGIC, vectors, lanes))
    for row, exponent, width in zip(partials, exponents, classes, strict=True):
        payload.append(int(width))
        payload.extend(EXPONENT.pack(int(exponent)))
        if width == 16:
            payload.extend(row.astype("<i2").tobytes())
        elif width == 24:
            octets = row.astype("<i4", copy=False).view(np.uint8).reshape(lanes, 4)
            payload.extend(octets[:, :3].tobytes())
    return bytes(payload)


def decode(payload, *, max_elements=1 << 24):
    """Reject malformed framing and restore every integer/exponent exactly."""
    data = memoryview(payload)
    if len(data) < HEADER.size:
        raise ValueError("truncated partial-vector header")
    magic, vectors, lanes = HEADER.unpack_from(data)
    if magic != MAGIC or not vectors or not lanes:
        raise ValueError("invalid partial-vector header")
    if (
        type(max_elements) is not int
        or max_elements < 1
        or vectors * lanes > max_elements
    ):
        raise ValueError("decoded partial array exceeds the declared element limit")
    # Every row needs a tag and exponent, even when all its values are zero.
    if vectors > (len(data) - HEADER.size) // 3:
        raise ValueError("declared vector count exceeds available framing")
    values = np.zeros((vectors, lanes), dtype=np.int32)
    exponents = np.empty(vectors, dtype=np.int16)
    offset = HEADER.size
    for index in range(vectors):
        if offset + 3 > len(data):
            raise ValueError("truncated vector metadata")
        width = data[offset]
        if width not in (0, 16, 24):
            raise ValueError("unsupported partial-vector tag")
        exponents[index] = EXPONENT.unpack_from(data, offset + 1)[0]
        offset += 3
        end = offset + lanes * (width // 8)
        if end > len(data):
            raise ValueError("truncated partial-vector payload")
        if width == 16:
            values[index] = np.frombuffer(data[offset:end], dtype="<i2")
        elif width == 24:
            octets = np.frombuffer(data[offset:end], dtype=np.uint8).reshape(lanes, 3)
            wide = octets.astype(np.int32)
            unsigned = wide[:, 0] | (wide[:, 1] << 8) | (wide[:, 2] << 16)
            values[index] = (unsigned ^ (1 << 23)) - (1 << 23)
        offset = end
    if offset != len(data):
        raise ValueError("trailing partial-vector payload")
    return values, exponents
