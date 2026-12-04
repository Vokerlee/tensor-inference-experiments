"""Elide redundant sign bits using a declared source bound and current scale.

For x>=c and a containing symmetric b-bit RNE grid with step s, c>=-s/2
implies q=RNE(x/s)>=0, including the exact negative-half tie. Such q fits in
b-1 unsigned bits. Existing exponent headers determine the payload widths;
no offset correction or altered quantization grid is introduced. This is a
conditional use of known lossless code narrowing, not new rounding algebra.
"""

from dataclasses import dataclass
from math import ceil

import numpy as np

from producer_affine_quant import pack_codes, unpack_codes


def widths(exponents, bits, lower_bound):
    if type(bits) is not int or not 2 <= bits <= 8:
        raise ValueError("symmetric source width from two to eight required")
    if (
        exponents.dtype != np.int16
        or not np.isfinite(exponents).all()
        or np.any(np.abs(exponents.astype(np.int32)) > 1000)
    ):
        raise ValueError("bounded INT16 binary scale headers required")
    result = np.full(exponents.shape, bits, np.uint8)
    if lower_bound is not None:
        if not np.isfinite(np.float32(lower_bound)):
            raise ValueError("finite declared FP32 lower bound required")
        step = np.ldexp(np.ones(exponents.shape, np.float64), exponents)
        result[np.float32(lower_bound) >= -step / 2] = bits - 1
    return result


@dataclass(frozen=True)
class PackedCodes:
    payload: np.ndarray
    exponents: np.ndarray
    plane_offsets: np.ndarray
    shape: tuple[int, int]
    bits: int
    lower_bound: float | None
    reduction: int

    @property
    def payload_bytes(self):
        # A policy byte, optional FP32 bound, and explicit plane directory.
        return (
            self.payload.nbytes
            + self.exponents.nbytes
            + self.plane_offsets.nbytes
            + 1
            + (4 if self.lower_bound is not None else 0)
        )

    def codes(self):
        row_widths = widths(self.exponents, self.bits, self.lower_bound)
        result = np.empty(self.shape, np.int8)
        m, c = self.shape
        for g, start in enumerate(range(0, c, self.reduction)):
            count = min(self.reduction, c - start)
            lengths = count * row_widths[:, g].astype(np.int64) // 8
            offsets = np.r_[0, np.cumsum(lengths)]
            assert offsets[-1] == int(self.plane_offsets[g + 1]) - int(
                self.plane_offsets[g]
            )
            plane = self.payload[
                int(self.plane_offsets[g]) : int(self.plane_offsets[g + 1])
            ]
            for b in (self.bits - 1, self.bits):
                selected = np.flatnonzero(row_widths[:, g] == b)
                if not len(selected):
                    continue
                packed = plane[offsets[selected, None] + np.arange(count * b // 8)]
                decoded = unpack_codes(packed, (len(selected), count), b)
                if b < self.bits:
                    decoded = (decoded.astype(np.int16) + (1 << (b - 1))).astype(
                        np.int8
                    )
                result[selected, start : start + count] = decoded
        return result


def pack(codes, exponents, *, bits, lower_bound=None, reduction=256):
    if (
        codes.dtype != np.int8
        or codes.ndim != 2
        or min(codes.shape) < 1
        or type(reduction) is not int
        or reduction < 8
        or reduction % 8
        or codes.shape[-1] % 8
        or exponents.shape != (len(codes), ceil(codes.shape[-1] / reduction))
    ):
        raise ValueError(
            "aligned M/C signed codes and matching physical-group scale headers required"
        )
    row_widths = widths(exponents, bits, lower_bound)
    limit = (1 << (bits - 1)) - 1
    if np.any(np.abs(codes.astype(np.int16)) > limit):
        raise ValueError("codes outside the symmetric source interval")
    planes = []
    directory = [0]
    m, c = codes.shape
    for g, start in enumerate(range(0, c, reduction)):
        count = min(reduction, c - start)
        lengths = count * row_widths[:, g].astype(np.int64) // 8
        offsets = np.r_[0, np.cumsum(lengths)]
        plane = np.empty(offsets[-1], np.uint8)
        for b in (bits - 1, bits):
            selected = np.flatnonzero(row_widths[:, g] == b)
            if not len(selected):
                continue
            q = codes[selected, start : start + count]
            if b < bits:
                if np.any(q < 0):
                    raise ValueError(
                        "declared lower-bound/scale contract contradicts negative codes"
                    )
                q = (q.astype(np.int16) - (1 << (b - 1))).astype(np.int8)
            packed = pack_codes(q, b)
            plane[offsets[selected, None] + np.arange(count * b // 8)] = packed
        planes.append(plane)
        directory.append(directory[-1] + len(plane))
    if directory[-1] >= 2**32:
        raise ValueError("source exceeds declared UINT32 plane directory")
    return PackedCodes(
        np.concatenate(planes),
        exponents.copy(),
        np.array(directory, np.uint32),
        tuple(codes.shape),
        bits,
        None if lower_bound is None else float(np.float32(lower_bound)),
        reduction,
    )
