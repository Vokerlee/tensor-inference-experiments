"""Exact joint coarse-byte/half-step query storage for the divided source rule.

Each lane stores an unsigned coarse byte and a two-bit ternary residual.
The coarse zero point remains an explicit pending header even if final fine
recoding chooses another center. This reference codec prices its real payload,
not physical bus beats, bank conflicts, a streaming implementation or energy.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Carrier:
    payload: np.ndarray
    coarse_zero_points: np.ndarray

    @property
    def payload_bytes(self):
        return self.payload.nbytes

    @property
    def pending_zero_point_bytes(self):
        return self.coarse_zero_points.nbytes

    def queries(self):
        """Return the signed coarse byte and original full fine integer query."""
        payload, zero = self.payload, self.coarse_zero_points
        if (
            payload.dtype != np.uint8
            or payload.ndim != 3
            or min(payload.shape) < 1
            or payload.shape[-1] % 5
            or zero.dtype != np.uint8
            or zero.shape != payload.shape[:-1]
        ):
            raise ValueError(
                "five-byte groups and explicit coarse UINT8 headers required"
            )
        groups = payload.reshape(*payload.shape[:-1], -1, 5).astype(np.uint64)
        words = np.bitwise_or.reduce(
            groups << np.arange(0, 40, 8, dtype=np.uint64), axis=-1
        )
        lanes = (words[..., None] >> np.arange(0, 40, 10, dtype=np.uint64)) & 1023
        lanes = lanes.reshape(*payload.shape[:-1], -1).astype(np.int16)
        residual = (lanes >> 8) - 1
        if np.any(residual > 1):
            raise ValueError("reserved ternary code in joint query payload")
        coarse = ((lanes & 255) - 128).astype(np.int8)
        center = 128 - zero.astype(np.int16)
        fine = 2 * (coarse.astype(np.int32) + center[..., None]) + residual
        if np.any(np.abs(fine) > 510):
            raise ValueError("fine query exceeds the containing source domain")
        return coarse, fine.astype(np.int32)


def pack(coarse, fine, coarse_centers):
    """Pack already evaluated containing affine8 and half-step queries exactly.

    This checks the declared divided-source residual invariant; it does not
    assume it for arbitrary reciprocal/FTZ quantizers. Scales are owned by the
    caller and are additional metadata. No final selected center is stored here.
    """
    if (
        coarse.dtype != np.int8
        or fine.dtype != np.int32
        or coarse.ndim != 3
        or min(coarse.shape) < 1
        or coarse.shape[-1] > 256
        or coarse.shape[-1] % 8
        or fine.shape != coarse.shape
        or coarse_centers.dtype != np.int16
        or coarse_centers.shape != coarse.shape[:-1]
        or np.any((coarse_centers < -127) | (coarse_centers > 128))
        or np.any(np.abs(fine.astype(np.int64)) > 510)
    ):
        raise ValueError(
            "bounded aligned coarse/fine queries and coarse centers required"
        )
    full_coarse = coarse.astype(np.int32) + coarse_centers[..., None]
    residual = fine - 2 * full_coarse
    if np.any(np.abs(residual) > 1):
        raise ValueError(
            "queries do not satisfy the divided-source ternary invariant"
        )
    lanes = (coarse.astype(np.int16) + 128).astype(np.uint64)
    lanes |= ((residual + 1).astype(np.uint64) << 8)
    groups = lanes.reshape(*coarse.shape[:-1], -1, 4)
    words = np.bitwise_or.reduce(
        groups << np.arange(0, 40, 10, dtype=np.uint64), axis=-1
    )
    packed = ((words[..., None] >> np.arange(0, 40, 8, dtype=np.uint64)) & 255)
    return Carrier(
        packed.reshape(*coarse.shape[:-1], -1).astype(np.uint8),
        (128 - coarse_centers).astype(np.uint8),
    )
