"""Static bank-preserving output-column layouts for temporal affine products.

This is a conditional layout model: output column n belongs to bank n modulo
capacity, and banks accept independently addressed partial outputs. It does
not establish that a target result memory implements that interface. A map is
prepared independently for every physical K group; scatter must precede the
ordered cross-K output accumulation. No network-wide channel order changes.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Eligibility:
    affine: np.ndarray
    ordinary_four: np.ndarray
    five: np.ndarray


def column_eligibility(codes: np.ndarray, block: int = 256) -> Eligibility:
    """Necessary weight-only legality for each [K group, output column]."""
    if (
        codes.dtype != np.int8
        or codes.ndim != 3
        or codes.shape[0] != 3
        or min(codes.shape) < 1
        or block not in (128, 256)
        or codes.shape[1] % block
        or np.any(codes == -128)
    ):
        raise ValueError("three symmetric INT8 tap matrices and physical K required")
    u, v, w = codes.astype(np.int32)
    transformed = np.stack((u, u + v + w, u - v + w, w))
    grouped = transformed.reshape(4, -1, block, codes.shape[-1])
    spans = grouped.max(axis=2) - grouped.min(axis=2)
    affine = np.all(spans <= 254, axis=0)
    ordinary = np.all(np.abs(grouped).max(axis=2) <= 127, axis=0)
    shared = (u + v).reshape(-1, block, codes.shape[-1])
    five = np.abs(shared).max(axis=1) <= 127
    return Eligibility(affine, ordinary, five)


def bank_preserving_order(good: np.ndarray, capacity: int = 128) -> np.ndarray:
    """Return [K group, output window, lane] original column IDs.

    Dummy columns in a partial final window are legal, have IDs >= actual N,
    and must be masked on stores. Every real or dummy column appears once;
    every output window retains one distinct bank per lane. Sorting only
    within each bank maximizes the number of all-good prefix windows under
    this fixed bank assignment. It need not minimize the full mixed-path cost.
    """
    if (
        good.dtype != np.bool_
        or good.ndim != 2
        or min(good.shape) < 1
        or not isinstance(capacity, int)
        or isinstance(capacity, bool)
        or capacity < 1
    ):
        raise ValueError("nonempty boolean [K group, N] and positive capacity required")
    groups, columns = good.shape
    windows = (columns + capacity - 1) // capacity
    padded = np.ones((groups, windows * capacity), dtype=np.bool_)
    padded[:, :columns] = good
    padded = padded.reshape(groups, windows, capacity)
    original = np.broadcast_to(
        np.arange(windows * capacity).reshape(1, windows, capacity), padded.shape
    )
    order = np.argsort(~padded, axis=1, kind="stable")
    return np.take_along_axis(original, order, axis=1)


def window_eligibility(good: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    """Gather legal column flags, treating masked dummy lanes as legal."""
    if good.dtype != np.bool_ or good.ndim != 2 or min(good.shape) < 1:
        raise ValueError("nonempty boolean column eligibility required")
    if (
        permutation.ndim != 3
        or permutation.shape[0] != good.shape[0]
        or permutation.dtype.kind not in "iu"
        or min(permutation.shape) < 1
        or permutation.min() < 0
    ):
        raise ValueError("nonnegative integer group/window/lane map required")
    width = permutation.shape[1] * permutation.shape[2]
    if not good.shape[1] <= width < good.shape[1] + permutation.shape[2]:
        raise ValueError("map width differs from padded output columns")
    expected = np.arange(width)
    if not np.all(np.sort(permutation.reshape(len(good), -1), axis=1) == expected):
        raise ValueError("map must cover real and dummy output columns exactly once")
    padded = np.ones((len(good), width), dtype=np.bool_)
    padded[:, : good.shape[1]] = good
    gathered = np.take_along_axis(padded, permutation.reshape(len(good), -1), axis=1)
    return gathered.reshape(permutation.shape).all(axis=2)


def ideal_union_cost(flags: Eligibility, permutation: np.ndarray) -> np.ndarray:
    """4/5/6 vectors per paired row under ideal source-side legality.

    This is a static screen, not an achievable lower bound for all possible
    algorithms. Zero-source/product reuse, current source eligibility, affine
    corrections, all transforms, routing and memory costs are excluded.
    """
    four = window_eligibility(flags.affine | flags.ordinary_four, permutation)
    five = window_eligibility(flags.five, permutation)
    return np.where(four, 4, np.where(five, 5, 6))
