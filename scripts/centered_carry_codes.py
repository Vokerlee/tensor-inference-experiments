"""Exact A9 recoding candidates; costs are declared work units, not energy.

A code q is represented as low + 256*high + center. All candidates preserve q.
The offset needs prepared column sums. The exhaustive mode is an expensive
opportunity ceiling, not a proposed lightweight streaming controller.
"""

from dataclasses import dataclass

import numpy as np


MODES = ("sign", "midrange", "exhaustive")


@dataclass(frozen=True)
class Recoding:
    centers: np.ndarray
    low: np.ndarray
    high: np.ndarray
    degree: np.ndarray
    original_degree: np.ndarray
    score: np.ndarray
    candidate_count: int


def recode(codes, *, mode, offset_price):
    if (
        codes.dtype != np.int32
        or codes.ndim != 2
        or min(codes.shape) < 1
        or codes.shape[1] > 256
        or np.any(np.abs(codes.astype(np.int64)) > 255)
        or mode not in MODES
        or type(offset_price) is not int
        or offset_price not in (0, 1, 2, 4)
    ):
        raise ValueError("row/K signed9 codes, declared candidates and price required")
    original = np.count_nonzero((codes < -128) | (codes > 127), axis=-1)
    centers = np.zeros(len(codes), np.int16)
    best = original.copy()
    if mode == "sign":
        candidates = [np.full(len(codes), c, np.int16) for c in (-127, 128)]
    elif mode == "midrange":
        # Integer midrange with ties toward +infinity; clamp to legal centers.
        midpoint = (codes.min(-1) + codes.max(-1) + 1) // 2
        candidates = [np.clip(midpoint, -127, 128).astype(np.int16)]
    else:
        candidates = (np.full(len(codes), c, np.int16) for c in range(-127, 129))
    count = 1
    for center in candidates:
        count += 1
        shifted = codes - center[:, None].astype(np.int32)
        degree = np.count_nonzero((shifted < -128) | (shifted > 127), axis=-1)
        score = degree + offset_price * (center != 0)
        better = score < best  # Baseline wins ties; no gratuitous sum correction.
        centers[better] = center[better]
        best[better] = score[better]
    shifted = codes - centers[:, None].astype(np.int32)
    high = ((shifted + 128) // 256).astype(np.int8)
    low = (shifted - 256 * high.astype(np.int32)).astype(np.int8)
    assert np.abs(high.astype(np.int16)).max(initial=0) <= 1
    return Recoding(
        centers,
        low,
        high,
        np.count_nonzero(high, axis=-1).astype(np.uint16),
        original.astype(np.uint16),
        best.astype(np.uint16),
        count,
    )
