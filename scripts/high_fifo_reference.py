"""Exact affine9 execution by sharing immutable HIGH-product references.

Source-only decisions precede required products. This functional NumPy
reference batches required seed products for convenience; it models neither
target timing nor a physical FIFO allocator. No decision matrix product is
performed. Scales and final K-group accumulation belong to the caller.
"""

from dataclasses import dataclass

import numpy as np

from binary_high_state import DENSE, DELTA, SPARSE, ZERO, prepare

NO_REFERENCE = np.uint16(65535)


@dataclass(frozen=True)
class ReferencePlan:
    schedule: object
    references: np.ndarray


@dataclass(frozen=True)
class Replay:
    integer: np.ndarray
    plan: ReferencePlan
    seed_products: dict
    work: dict


def plan(high, *, degree_limit=4, reuse=True):
    schedule = prepare(
        high,
        tail_complement=True,
        live=reuse,
        degree_limit=degree_limit,
        delta_limit=0,
    )
    references = np.full(len(high), NO_REFERENCE, np.uint16)
    previous = None
    for row, route in enumerate(schedule.routes):
        if route == ZERO:
            continue
        if route == DELTA:
            if previous is None or schedule.updates[row]:
                raise ValueError("exact reference reuse requires a seed and no updates")
            np.testing.assert_array_equal(schedule.high[row], schedule.high[previous])
            references[row] = previous
        else:
            references[row] = row
            previous = row
    references.flags.writeable = False
    return ReferencePlan(schedule, references)


def multiply(source, weights, *, degree_limit=4, reuse=True):
    codes = source.codes
    centers = source.centers
    if (
        source.mode != "zero-point9-unsigned"
        or codes.dtype != np.int32
        or codes.ndim != 3
        or codes.shape[0] != 1
        or not 1 <= codes.shape[1] <= 128
        or np.any((codes < 0) | (codes > 511))
        or centers.dtype != np.int16
        or centers.shape != codes.shape[:-1]
        or np.any((centers < -511) | (centers > 0))
        or weights.dtype != np.int8
        or weights.ndim != 2
        or weights.shape[0] != codes.shape[-1]
        or not 1 <= weights.shape[1] <= 128
    ):
        raise ValueError(
            "one affine9 M128/K256 source and matching signed W8/N128 required"
        )
    decision = plan(
        (codes[0] >> 8).astype(np.uint8), degree_limit=degree_limit, reuse=reuse
    )
    schedule = decision.schedule
    low = codes[0] & 255
    low_rows = np.flatnonzero(np.any(low != 0, axis=-1))
    dense_rows = np.flatnonzero(schedule.routes == DENSE)
    floating_weights = weights.astype(np.float32)
    low_product = np.zeros((len(low), weights.shape[1]), np.int32)
    if len(low_rows):
        low_product[low_rows] = (
            low[low_rows].astype(np.float32) @ floating_weights
        ).astype(np.int32)
    dense_product = (
        schedule.high[dense_rows].astype(np.float32) @ floating_weights
    ).astype(np.int32)
    seeds = {int(row): dense_product[index] for index, row in enumerate(dense_rows)}
    sparse_steps = 0
    for row in np.flatnonzero(schedule.routes == SPARSE):
        value = np.zeros(weights.shape[1], np.int32)
        for k, sign in schedule.updates[row]:
            value += sign * weights[k].astype(np.int32)
            sparse_steps += 1
        seeds[int(row)] = value
    for value in seeds.values():
        value.flags.writeable = False
        assert np.all((value >= -32768) & (value <= 32767))
    sums = weights.sum(axis=0, dtype=np.int32)
    shifted_centers = centers[0].astype(np.int32) + 256 * schedule.complements.astype(
        np.int32
    )
    integer = low_product + shifted_centers[:, None] * sums[None]
    for row, reference in enumerate(decision.references):
        if reference != NO_REFERENCE:
            integer[row] += 256 * seeds[int(reference)]
    assert np.abs(integer).max(initial=0) < 2**24
    work = dict(
        degree_limit=degree_limit,
        low_array_vectors=len(low_rows),
        high_array_vectors=len(dense_rows),
        sparse_weight_row_updates=sparse_steps,
        exact_reference_rows=int(np.count_nonzero(schedule.routes == DELTA)),
        high_seed_products=len(seeds),
        row_reference_bytes=decision.references.nbytes if reuse else 0,
        additional_numeric_state_bytes=0,
        additional_snapshot_copies=0,
        offset_rows=int(np.count_nonzero(shifted_centers)) if np.any(sums) else 0,
        sumw_values=weights.shape[1],
        decision_matrix_products=0,
    )
    return Replay(integer, decision, seeds, work)
