"""Packed current-input affine quantization with shared physical-group scales.

This is an established asymmetric-quantization baseline. Per-cell offsets need
explicit reconstruction or weight-sum corrections, not free fixed-bias folding.
The reference computes containing ranges accurately; it does not cost a circuit
for observing them or claim that packed bytes shrink physical transactions.
"""

from dataclasses import dataclass
from math import ceil

import numpy as np


def pack_codes(codes, bits):
    if type(bits) is not int or not 1 <= bits <= 8:
        raise ValueError("a signed storage width from one to eight required")
    shift = 1 << (bits - 1)
    if (
        codes.dtype != np.int8
        or codes.ndim != 2
        or codes.shape[-1] % 8
        or np.any(codes < -shift)
        or np.any(codes.astype(np.int16) >= shift)
    ):
        raise ValueError(
            "aligned signed integer codes within the declared width required"
        )
    unsigned = (codes.astype(np.int16) + shift).astype(np.uint8)
    raw = ((unsigned[..., None] >> np.arange(bits)) & 1).astype(np.uint8)
    return np.packbits(raw.reshape(len(codes), -1), axis=-1, bitorder="little")


def unpack_codes(payload, shape, bits):
    raw = np.unpackbits(payload, axis=-1, bitorder="little")
    raw = raw.reshape(*shape, bits).astype(np.int16)
    unsigned = (raw * (1 << np.arange(bits))).sum(-1, dtype=np.int16)
    return (unsigned - (1 << (bits - 1))).astype(np.int8)


@dataclass(frozen=True)
class PackedSource:
    payload: np.ndarray
    headers: np.ndarray
    offsets: np.ndarray
    shape: tuple[int, int]
    bits: int
    cell: int
    reduction: int

    @property
    def payload_bytes(self):
        return self.payload.nbytes + self.headers.nbytes + self.offsets.nbytes

    def steps(self):
        if self.headers.dtype == np.int16:
            return np.ldexp(np.ones(self.headers.shape, np.float32), self.headers)
        return self.headers

    def codes(self):
        return unpack_codes(self.payload, self.shape, self.bits)

    def values(self):
        c = self.shape[-1]
        steps = np.repeat(self.steps(), self.reduction, axis=-1)[:, :c]
        offsets = np.repeat(self.offsets, self.cell, axis=-1)[:, :c]
        return np.add(
            self.codes().astype(np.float32) * steps, offsets, dtype=np.float32
        )


def containing_steps(maximum, limit, binary):
    """Upward normal FP32 steps or exact representable binary steps.

    FP64 range differences are reference work per cell. A hardware observer
    needs a specified conservative FP32 subtraction/exception implementation.
    """
    exact = np.where(maximum > 0, maximum / limit, 1)
    if binary:
        fraction, exponent = np.frexp(exact)
        exponent -= fraction == 0.5
        headers = exponent.astype(np.int16)
        with np.errstate(over="ignore", under="ignore"):
            steps = np.ldexp(np.ones(headers.shape, np.float32), headers)
    else:
        with np.errstate(over="ignore", under="ignore"):
            steps = exact.astype(np.float32)
            steps = np.where(
                steps.astype(np.float64) < exact,
                np.nextafter(steps, np.float32(np.inf)),
                steps,
            )
        headers = steps
    if not np.isfinite(steps).all() or np.any(steps < np.finfo(np.float32).tiny):
        raise ValueError("normal finite FP32 scales required; retain a fallback")
    return headers, steps


def encode(values, *, bits=4, cell=128, reduction=256, binary=True):
    """Observe each cell's live min/max, sharing one scale across a reduction.

    Inactive tail channels never contribute to a cell's range. Constant cells
    use signed code0 and their exact original FP32 offset, avoiding cancellation
    of tiny constants against a synthetic unit scale. No clipping is permitted.
    """
    if (
        values.dtype != np.float32
        or values.ndim != 2
        or min(values.shape) < 1
        or not np.isfinite(values).all()
        or type(bits) is not int
        or not 2 <= bits <= 8
        or type(cell) is not int
        or cell < 1
        or type(reduction) is not int
        or reduction < cell
        or reduction % cell
        or values.shape[-1] % 8
        or type(binary) is not bool
    ):
        raise ValueError(
            "finite FP32 rows, byte-aligned channels and complete aligned scale cells required"
        )
    m, c = values.shape
    padded_c = ceil(c / reduction) * reduction
    padded = np.pad(values, ((0, 0), (0, padded_c - c)))
    grouped = padded.reshape(m, -1, cell)
    valid = (np.arange(padded_c) < c).reshape(-1, cell)
    active = valid.any(-1)
    low = np.where(valid, grouped, np.inf).min(-1)
    high = np.where(valid, grouped, -np.inf).max(-1)
    low[:, ~active] = high[:, ~active] = 0
    span = high.astype(np.float64) - low.astype(np.float64)
    maxima = span.reshape(m, -1, reduction // cell).max(-1)
    limit = (1 << bits) - 1
    headers, steps = containing_steps(maxima, limit, binary)
    per_cell = np.repeat(steps, reduction // cell, axis=-1)
    with np.errstate(over="ignore", invalid="ignore"):
        residual = np.subtract(grouped, low[..., None], dtype=np.float32)
        residual = np.where(valid, residual, 0)
        unsigned = np.rint(residual / per_cell[..., None])
    if (
        not np.isfinite(unsigned).all()
        or np.any(unsigned < 0)
        or np.any(unsigned > limit)
    ):
        raise ValueError("affine code outside its finite containing interval")
    shift = 1 << (bits - 1)
    offsets = np.add(low, shift * per_cell, dtype=np.float32)
    constant = span == 0
    unsigned = np.where(constant[..., None], shift, unsigned).astype(np.uint8)
    offsets = np.where(constant, low, offsets).astype(np.float32)
    unsigned = unsigned.reshape(m, -1)[:, :c]
    payload = pack_codes((unsigned.astype(np.int16) - shift).astype(np.int8), bits)
    if not np.isfinite(offsets).all():
        raise ValueError("finite FP32 affine offsets required")
    return PackedSource(
        payload,
        headers,
        offsets[:, : ceil(c / cell)].copy(),
        tuple(values.shape),
        bits,
        cell,
        reduction,
    )
