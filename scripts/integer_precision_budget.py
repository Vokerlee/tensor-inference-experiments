"""Code-only incremental source-error budgets for fine INT8 activations.

Supports a declared linear coarse mapping or small-code zeroing. Six-byte
summaries and integer comparisons control additional real source error relative
to the fine reconstruction. Receiving arithmetic, original-source error and
network quality are separate. No target energy or broad novelty claim.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


def validate_action(kind, parameter):
    if not isinstance(parameter, int) or isinstance(parameter, bool):
        raise ValueError("an integer action parameter is required")
    if kind == "linear" and 2 <= parameter <= 7:
        return 2 ** (parameter - 1) - 1
    if kind == "prune" and 0 <= parameter <= 7:
        return 1
    raise ValueError("known linear width2..7 or pruning threshold0..7 required")


@lru_cache(maxsize=6)
def coarse_table(width):
    limit = validate_action("linear", width)
    value = np.arange(-127, 128, dtype=np.int32) * limit
    table = (np.sign(value) * ((np.abs(value) + 63) // 127)).astype(np.int8)
    table.flags.writeable = False
    return table


def check_codes(fine):
    if (
        fine.dtype != np.int8
        or fine.ndim != 3
        or min(fine.shape) < 1
        or fine.shape[-1] not in (128, 256)
        or np.any(fine == -128)
    ):
        raise ValueError(
            "nonempty symmetric INT8 rows of whole K128/K256 groups required"
        )


def map_codes(fine, *, kind, parameter):
    check_codes(fine)
    validate_action(kind, parameter)
    if kind == "linear":
        return coarse_table(parameter)[fine.astype(np.int16) + 127]
    return np.where(np.abs(fine.astype(np.int16)) <= parameter, 0, fine).astype(np.int8)


@dataclass(frozen=True)
class CodeBudget:
    payload: np.ndarray
    kind: str
    parameter: int
    group: int

    @property
    def payload_bytes(self):
        return self.payload.nbytes


def pack(upper, norm):
    if (
        upper.dtype != np.uint32
        or norm.dtype != np.uint32
        or upper.shape != norm.shape
        or np.any(upper >= 1 << 20)
        or np.any(norm >= 1 << 22)
    ):
        raise ValueError("matching bounded uint32 U20/F22 fields required")
    words = upper.astype(np.uint64) | (norm.astype(np.uint64) << 20)
    return ((words[..., None] >> (8 * np.arange(6, dtype=np.uint64))) & 255).astype(
        np.uint8
    )


def unpack(summary):
    validate_action(summary.kind, summary.parameter)
    data = summary.payload
    if (
        data.dtype != np.uint8
        or data.ndim != 3
        or data.shape[-1] != 6
        or min(data.shape) < 1
        or summary.group not in (128, 256)
        or np.any(data[..., 5] & 252)
    ):
        raise ValueError("six-byte group summaries with zero padding required")
    word = np.sum(
        data.astype(np.uint64) << (8 * np.arange(6, dtype=np.uint64)),
        axis=-1,
        dtype=np.uint64,
    )
    upper = (word & ((1 << 20) - 1)).astype(np.uint32)
    norm = (word >> 20).astype(np.uint32)
    if np.any((norm == 0) & (upper != 0)):
        raise ValueError("zero fine norm must have a zero incremental summary")
    return upper, norm


def linear_upper_summary(fine, norm, parameter):
    """Linear-map U, reusing an already computed exact sum of fine-code squares."""
    limit = validate_action("linear", parameter)
    candidate = map_codes(fine, kind="linear", parameter=parameter).astype(np.int32)
    values = fine.astype(np.int32)
    residual = 127 * candidate - limit * values
    squared = (residual * residual).sum(-1, dtype=np.uint32)
    absolute = np.abs(residual).sum(-1, dtype=np.uint32)
    shift = 22 - (254 * limit - 1).bit_length()
    upper = squared + ((absolute + (1 << (shift - 1)) - 1) >> (shift - 1)) + 1
    return np.where(norm > 0, upper, 0).astype(np.uint32)


def observe(fine, *, kind="linear", parameter=4):
    check_codes(fine)
    validate_action(kind, parameter)
    values = fine.astype(np.int32)
    norm = (values * values).sum(-1, dtype=np.uint32)
    if kind == "linear":
        upper = linear_upper_summary(fine, norm, parameter)
    else:
        candidate = map_codes(fine, kind=kind, parameter=parameter).astype(np.int32)
        residual = values - candidate
        upper = (residual * residual).sum(-1, dtype=np.uint32)
    return CodeBudget(pack(upper, norm), kind, parameter, fine.shape[-1])


def accepts_dyadic_budget(
    upper, norm, limit, *, tolerance_bits, fp32_store_guard=False
):
    """Compare a bounded integer U/F source certificate, with optional store guard."""
    if (
        not isinstance(tolerance_bits, int)
        or isinstance(tolerance_bits, bool)
        or not 2 <= tolerance_bits <= 8
    ):
        raise ValueError("a dyadic tolerance exponent from two to eight required")
    if not isinstance(fp32_store_guard, bool):
        raise ValueError("explicit boolean reconstruction guard required")
    if (
        upper.dtype != np.uint32
        or norm.dtype != np.uint32
        or upper.shape != norm.shape
        or np.any(upper >= 1 << 20)
        or np.any(norm >= 1 << 22)
        or not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= 63
    ):
        raise ValueError(
            "matching bounded uint32 arrays and integer limit1..63 required"
        )
    budget = limit**2 * norm.astype(np.uint64)
    if fp32_store_guard:
        budget = budget - ((budget + 8191) >> 13)
    return (upper.astype(np.uint64) << (2 * tolerance_bits)) <= budget


def select(summary, *, tolerance_bits, fp32_store_guard=False):
    """Bound additional source L2 error relative to fine INT8.

    Linear mode uses current maximum and normal finite upward FP32 scales.
    Optional guarding covers ordinary FP32 reconstruction with normal finite
    nonzero products; receiving arithmetic and later operators are separate.
    """
    upper, norm = unpack(summary)
    return accepts_dyadic_budget(
        upper,
        norm,
        validate_action(summary.kind, summary.parameter),
        tolerance_bits=tolerance_bits,
        fp32_store_guard=fp32_store_guard,
    )
