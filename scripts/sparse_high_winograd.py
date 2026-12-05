"""Exact high-weight F2 correction through a declared ELL vector reference.

Fixed column-aligned slots, padding and source-gather obligations are explicit.
This is an experimental computation contract, not assumed vector hardware or
target timing. Runtime selection uses current part presence and prepared degree;
no extra receiving matrix multiplication chooses an execution path.
"""

from dataclasses import dataclass
from functools import cached_property
import struct

import numpy as np

from probe_spatial_affine_winograd import direct_vectors
from spatial_affine_winograd import A, ENDPOINT_FACTORS, split_codes, transform_source
from spatial_digit_execution import (
    PreparedWeights,
    direct_outputs,
    dot_i8,
    prepare as prepare_digits,
)


@dataclass(frozen=True)
class ColumnELL:
    indices: np.ndarray
    values: np.ndarray
    columns: int
    nonzeros: int

    @property
    def steps(self):
        return len(self.indices)

    def to_bytes(self):
        return (
            struct.pack("<HH", self.steps, self.columns)
            + self.indices.tobytes()
            + self.values.tobytes()
        )

    @property
    def payload_bytes(self):
        # Two UINT16 header fields: steps and live columns. Input extent and
        # descriptor addresses are shared bank metadata, outside this payload.
        return 4 + self.indices.nbytes + self.values.nbytes

    @cached_property
    def read_contracts(self):
        return {
            str(b): {
                str(m): read_obligations(self, b, multicast=m) for m in (False, True)
            }
            for b in (32, 64, 128, 256)
        }


def compile_column_ell(high: np.ndarray) -> ColumnELL:
    if (
        high.dtype != np.int8
        or high.ndim != 2
        or not 1 <= high.shape[0] <= 256
        or not 1 <= high.shape[1] <= 128
        or np.abs(high.astype(np.int16)).max(initial=0) > 9
    ):
        raise ValueError("INT8 high-weight K256/N128 panel required")
    count = np.count_nonzero(high, axis=0)
    steps = int(count.max(initial=0))
    indices = np.zeros((steps, 128), np.uint8)
    values = np.zeros((steps, 128), np.int8)
    for column in range(high.shape[1]):
        live = np.flatnonzero(high[:, column])
        indices[: len(live), column] = live
        values[: len(live), column] = high[live, column]
    return ColumnELL(indices, values, high.shape[1], int(count.sum()))


def read_obligations(program: ColumnELL, banks: int, *, multicast: bool):
    """Fixed ELL-slot read rounds under modulo banks, one INT16 word per bank.

    Perfect address routing is only a declared optimistic lower bound. Equal
    source addresses share a read only with multicast enabled. Slots serialize;
    cross-slot rescheduling is not assumed. This does not measure chip cycles.
    """
    if type(banks) is not int or banks < 1:
        raise ValueError("a positive bank count is required")
    rounds = words = 0
    for index, value in zip(program.indices, program.values):
        addresses = index[value != 0].astype(np.int32)
        if multicast:
            addresses = np.unique(addresses)
        counts = np.bincount(addresses % banks, minlength=banks)
        rounds += int(counts.max(initial=0))
        words += len(addresses)
    return dict(read_rounds=rounds, scalar_words=words)


def vector_correction(source: np.ndarray, program: ColumnELL):
    """Execute every padded slot: gather INT16-range source, multiply, add INT32.

    Each loop describes 128 output lanes; unsupported gather/broadcast hardware
    is not supplied by this NumPy reference. No dense matrix product is used.
    """
    if (
        source.dtype != np.int32
        or source.ndim != 2
        or not 1 <= source.shape[1] <= 256
        or np.abs(source.astype(np.int64)).max(initial=0) > 508
        or np.any(program.indices >= source.shape[1])
        or np.abs(program.values.astype(np.int16)).max(initial=0) > 9
    ):
        raise ValueError(
            "bounded current F2 source and compiled high-weight program required"
        )
    result = np.zeros((len(source), 128), np.int32)
    for index, value in zip(program.indices, program.values):
        result += source[:, index] * value.astype(np.int32)
    return result[:, : program.columns]


@dataclass(frozen=True)
class Prepared:
    matrix: PreparedWeights
    programs: tuple[ColumnELL, ...]


def prepare(weights):
    digits = prepare_digits(weights)
    return Prepared(digits, tuple(compile_column_ell(p) for p in digits.digits[1]))


def evaluate(source, weights: Prepared, *, degree_limit: int | None):
    """Replace eligible LH+HH terms on the ORIGINAL fast-row subset only.

    The unchanged original selector isolates the backend substitution, rather
    than crediting a new cost policy. None admits all nonempty high banks;
    integer limits admit a prepared high bank when max column degree <= limit.
    No source offsets or weight recentering are added here.
    """
    if degree_limit is not None and (type(degree_limit) is not int or degree_limit < 0):
        raise ValueError("nonnegative degree limit or None required")
    raw = transform_source(source)
    source_digits = split_codes(raw)
    presence = np.stack([np.any(p != 0, axis=2) for p in source_digits], axis=-1)
    candidate = presence.sum(-1).T @ weights.matrix.presence.sum(-1)
    direct = direct_vectors(source)
    fast = np.flatnonzero(candidate < direct)
    slow = np.flatnonzero(candidate >= direct)
    products = np.zeros((16, len(fast), len(weights.matrix.original)), np.int32)
    pair = np.zeros((2, 2), np.int64)
    planes = []
    for plane, program in enumerate(weights.programs):
        admitted = program.steps > 0 and (
            degree_limit is None or program.steps <= degree_limit
        )
        active_wide = np.flatnonzero(np.any(presence[plane, fast], axis=-1))
        old_high_vectors = int(presence[plane, fast].sum()) if program.steps else 0
        for high_a, part in enumerate(source_digits):
            active = np.flatnonzero(presence[plane, fast, high_a])
            if not len(active):
                continue
            for high_w in range(2):
                if (high_w and admitted) or not weights.matrix.presence[plane, high_w]:
                    continue
                products[plane, active] += dot_i8(
                    part[plane, fast[active]], weights.matrix.digits[high_w][plane]
                ) * np.int32(128 ** (high_a + high_w))
                pair[high_a, high_w] += len(active)
        if admitted and len(active_wide):
            products[plane, active_wide] += vector_correction(
                raw[plane, fast[active_wide]], program
            ) * np.int32(128)
        planes.append(
            dict(
                plane=plane,
                degree=program.steps,
                high_nonzeros=program.nonzeros,
                admitted=admitted,
                active_rows=len(active_wide),
                old_high_matrix_vectors=old_high_vectors,
                removed_high_matrix_vectors=old_high_vectors if admitted else 0,
                sparse_vector_steps=len(active_wide) * program.steps if admitted else 0,
                sparse_nonzero_scalar_products=(
                    len(active_wide) * program.nonzeros if admitted else 0
                ),
                sparse_physical_lane_cells=(
                    len(active_wide) * program.steps * 128 if admitted else 0
                ),
                correction_shift_add_vectors=2 * len(active_wide) if admitted else 0,
                static_dense_high_bank_bytes=32768 if program.steps else 0,
                static_ell_bytes=program.payload_bytes if admitted else 0,
                reads=program.read_contracts if admitted else {},
            )
        )
    products *= ENDPOINT_FACTORS[:, None, None].astype(np.int32)
    grid = products.reshape(4, 4, len(fast), len(weights.matrix.original)).transpose(
        2, 3, 0, 1
    )
    numerator = A.astype(np.int32) @ grid @ A.astype(np.int32).T
    assert not np.any(numerator % 4)
    result = np.empty((len(source), len(weights.matrix.original), 2, 2), np.int32)
    result[fast] = numerator // 4
    fallback_vectors = 0
    if len(slow):
        result[slow], fallback_vectors = direct_outputs(
            source[slow], weights.matrix.original
        )
    removed = sum(p["removed_high_matrix_vectors"] for p in planes)
    old_issued = int(np.minimum(candidate, direct).sum())
    assert int(pair.sum()) + fallback_vectors + removed == old_issued
    return result, dict(
        original_issued_vectors=old_issued,
        issued_vectors=int(pair.sum()) + fallback_vectors,
        removed_high_matrix_vectors=removed,
        fast_rows=len(fast),
        fallback_rows=len(slow),
        fallback_vectors=fallback_vectors,
        digit_pair_vectors=pair.tolist(),
        planes=planes,
    )
