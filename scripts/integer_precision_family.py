"""Shared-state INT4/INT6/INT8 source-query families with integer error gates.

Linear maps reuse the original U/F certificate. Shift maps round fine codes
right by4 or2 bits, saturate to signed4/6-bit limits, and scale by16 or4.
For finite normal reconstruction products, their real incremental squared error
is exactly s8**2 times an integer squared-residual sum. No receiving GEMM.
"""

from dataclasses import dataclass

import numpy as np

from integer_precision_budget import (
    accepts_dyadic_budget,
    check_codes,
    linear_upper_summary,
    map_codes,
)

LAYOUTS = {"linear": (20, 20, 22, 8), "shift": (16, 12, 22, 7)}


def layout(mapping):
    if mapping not in LAYOUTS:
        raise ValueError("declared linear or shift family required")
    return LAYOUTS[mapping]


def map_query(fine, mapping, width):
    check_codes(fine)
    layout(mapping)
    if width not in (4, 6, 8):
        raise ValueError("query width4,6,8 required")
    if width == 8:
        return fine.copy()
    if mapping == "linear":
        return map_codes(fine, kind="linear", parameter=width)
    shift = 8 - width
    values = fine.astype(np.int16)
    magnitude = np.abs(values)
    quotient, remainder = magnitude >> shift, magnitude & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    increment = (remainder > half) | ((remainder == half) & ((quotient & 1) != 0))
    rounded = np.sign(values) * (quotient + increment)
    return np.clip(rounded, -(1 << (width - 1)), (1 << (width - 1)) - 1).astype(np.int8)


@dataclass(frozen=True)
class FamilySummary:
    payload: np.ndarray
    mapping: str
    group: int

    @property
    def payload_bytes(self):
        return self.payload.nbytes


def unpack(summary):
    b4, b6, bn, count = layout(summary.mapping)
    data = summary.payload
    used = b4 + b6 + bn
    if (
        data.dtype != np.uint8
        or data.ndim != 3
        or data.shape[-1] != count
        or min(data.shape) < 1
        or summary.group not in (128, 256)
    ):
        raise ValueError("nonempty packed family with whole K128/K256 groups required")
    words = np.sum(
        data.astype(np.uint64) << (8 * np.arange(count, dtype=np.uint64)),
        axis=-1,
        dtype=np.uint64,
    )
    if np.any(words >> used):
        raise ValueError("nonzero family padding")
    upper4 = (words & ((1 << b4) - 1)).astype(np.uint32)
    upper6 = ((words >> b4) & ((1 << b6) - 1)).astype(np.uint32)
    norm = ((words >> (b4 + b6)) & ((1 << bn) - 1)).astype(np.uint32)
    if np.any((norm == 0) & ((upper4 != 0) | (upper6 != 0))):
        raise ValueError("zero fine norm must have zero query errors")
    return upper4, upper6, norm


def observe(fine, *, mapping="linear"):
    check_codes(fine)
    b4, b6, bn, count = layout(mapping)
    values = fine.astype(np.int32)
    norm = (values * values).sum(-1, dtype=np.uint32)
    upper = []
    for width in (4, 6):
        if mapping == "linear":
            value = linear_upper_summary(fine, norm, width)
        else:
            residual = (
                map_query(fine, mapping, width).astype(np.int32) << (8 - width)
            ) - values
            value = (residual * residual).sum(-1, dtype=np.uint32)
        upper.append(value)
    if (
        np.any(upper[0] >= 1 << b4)
        or np.any(upper[1] >= 1 << b6)
        or np.any(norm >= 1 << bn)
    ):
        raise ValueError("family accumulator exceeds declared field")
    words = (
        upper[0].astype(np.uint64)
        | (upper[1].astype(np.uint64) << b4)
        | (norm.astype(np.uint64) << (b4 + b6))
    )
    payload = (
        (words[..., None] >> (8 * np.arange(count, dtype=np.uint64))) & 255
    ).astype(np.uint8)
    return FamilySummary(payload, mapping, fine.shape[-1])


def choose(summary, *, tolerance_bits, fp32_store_guard=False):
    upper4, upper6, norm = unpack(summary)
    selected = np.full(norm.shape, 8, dtype=np.uint8)
    # Each candidate is checked independently: nonnested grids do not order
    # per-vector errors monotonically by nominal bit width.
    for width, upper in ((6, upper6), (4, upper4)):
        limit = (1 << (width - 1)) - 1 if summary.mapping == "linear" else 1
        accepted = accepts_dyadic_budget(
            upper,
            norm,
            limit,
            tolerance_bits=tolerance_bits,
            fp32_store_guard=fp32_store_guard,
        )
        selected[accepted] = width
    return selected
