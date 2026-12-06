"""Known index/bitmap coding applied to a bounded virtual sign extension.

This is a numerical/byte reference, not a new compression principle or target
decoder schedule. The base LOW/sign identity is shared with the S<=8 control.
"""

import struct

import numpy as np

from sparse_sign_extension import Packet, restore_codes


BITMAP = 32


def pack(codes: np.ndarray, step: np.float32) -> Packet:
    if (
        codes.dtype != np.int32
        or codes.ndim != 1
        or not 1 <= codes.size <= 256
        or np.any((codes < -255) | (codes > 255))
        or not isinstance(step, np.float32)
        or not np.isfinite(step)
        or step < np.finfo(np.float32).tiny
    ):
        raise ValueError("bounded I32 row and normal positive FP32 step required")
    mask = (codes < -128) | (codes > 127)
    positions = np.flatnonzero(mask)
    if len(positions) <= min(31, (codes.size + 7) // 8):
        marker = len(positions)
        body = positions.astype(np.uint8).tobytes()
    else:
        marker = BITMAP
        body = np.packbits(mask, bitorder="little").tobytes()
    low = (codes & 255).astype(np.uint8).tobytes()
    return Packet(low, struct.pack("<fB", float(step), marker) + body)


def unpack(packet: Packet):
    k = len(packet.low)
    if not 1 <= k <= 256 or len(packet.header) < 5:
        raise ValueError("invalid LOW/header length")
    value, marker = struct.unpack_from("<fB", packet.header)
    step = np.float32(value)
    if not np.isfinite(step) or step < np.finfo(np.float32).tiny:
        raise ValueError("invalid scale")
    body = packet.header[5:]
    mask = np.zeros(k, np.bool_)
    if marker < BITMAP:
        if marker != len(body) or any(p >= k for p in body):
            raise ValueError("invalid index-list length or index")
        if any(a >= b for a, b in zip(body, body[1:])):
            raise ValueError("indices must be sorted and unique")
        if marker > min(31, (k + 7) // 8):
            raise ValueError("noncanonical long index list")
        mask[list(body)] = True
    elif marker == BITMAP:
        if len(body) != (k + 7) // 8:
            raise ValueError("invalid bitmap length")
        bits = np.unpackbits(np.frombuffer(body, np.uint8), bitorder="little")
        if np.any(bits[k:]):
            raise ValueError("nonzero bitmap padding")
        mask[:] = bits[:k]
        if int(mask.sum()) <= min(31, (k + 7) // 8):
            raise ValueError("noncanonical bitmap")
    else:
        raise ValueError("reserved marker")
    low = np.frombuffer(packet.low, dtype=np.int8)
    # Also rejects the unrepresentable overflow-with-zero-LOW endpoint.
    restore_codes(low, mask)
    return low, mask, step
