"""Exact bounded integer-vector storage with zero/16/24/32-bit payloads.

Width selection from the current write is established range compression, not a
new quantizer. Two header bytes carry mode and valid length. Physical ports,
allocation and throughput require separate models; packets are a CPU reference.
"""

import numpy as np

WIDTHS = (0, 2, 3, 4)


def encode(value):
    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.int32
        or value.ndim != 1
        or not 1 <= len(value) <= 128
    ):
        raise ValueError("INT32 vector of1..128 values required")
    lower, upper = int(value.min()), int(value.max())
    if lower == upper == 0:
        mode, payload = 0, b""
    elif lower >= -(1 << 15) and upper < 1 << 15:
        mode, payload = 1, value.astype("<i2").tobytes()
    elif lower >= -(1 << 23) and upper < 1 << 23:
        mode = 2
        payload = value.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    else:
        mode, payload = 3, value.astype("<i4").tobytes()
    return bytes((mode, len(value))) + payload


def decode(packet):
    if not isinstance(packet, bytes) or len(packet) < 2:
        raise ValueError("complete byte packet required")
    mode, length = packet[:2]
    if mode > 3 or not 1 <= length <= 128 or len(packet) != 2 + WIDTHS[mode] * length:
        raise ValueError("valid integer-vector mode/length and exact payload required")
    if mode == 0:
        return np.zeros(length, np.int32)
    if mode != 2:
        return np.frombuffer(
            packet, offset=2, dtype="<i2" if mode == 1 else "<i4"
        ).astype(np.int32)
    raw = np.frombuffer(packet, offset=2, dtype=np.uint8).reshape(length, 3)
    padded = np.empty((length, 4), np.uint8)
    padded[:, :3] = raw
    padded[:, 3] = np.where(raw[:, 2] & 128, 255, 0)
    return padded.view("<i4").reshape(length).astype(np.int32)
