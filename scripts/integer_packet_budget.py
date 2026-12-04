"""Small fixed dynamic program for four precision cells sharing a source scale.

This is an experimental instance of established multiple-choice allocation,
not an algorithm-novelty or hardware-speed claim. Exact integer errors concern
the fine INT8 source query only. Statistics, DP state, tags and decode cost
must be charged separately from receiving matrix computation.
"""

import numpy as np

from integer_precision_budget import check_codes


def observe(fine):
    check_codes(fine)
    if fine.shape[-1] != 128:
        raise ValueError("four32-value cells require a128-value source packet")
    cells = fine.reshape(-1, 4, 32).astype(np.int32)
    fields = [np.square(cells).sum(-1, dtype=np.uint32)]
    for bits in (4, 6):
        step = 1 << (8 - bits)
        codes = np.clip(
            np.rint(cells.astype(np.float64) / step),
            -(1 << (bits - 1)),
            (1 << (bits - 1)) - 1,
        ).astype(np.int32)
        fields.append(np.square(step * codes - cells).sum(-1, dtype=np.uint32))
    return np.stack(fields, axis=-1)


def select(statistics, *, tolerance_bits=3, allocation="pooled"):
    """Minimize payload bytes, then integer SSE, then the packed mode byte.

    Modes0/1/2 mean4/6/8bits in each32-value cell. All four cells share the
    caller's fine128-value scale. There are nine incremental cost states,
    measured in8bytes above a64-byte all4-bit packet. The factor8192 reserves
    the existing normal-finite FP32-store guard; this is not a network bound.
    """
    if (
        statistics.dtype != np.uint32
        or statistics.ndim != 3
        or statistics.shape[1:] != (4, 3)
        or statistics.shape[0] < 1
        or not isinstance(tolerance_bits, int)
        or isinstance(tolerance_bits, bool)
        or not 2 <= tolerance_bits <= 8
    ):
        raise ValueError("nonempty uint32 packet statistics and tolerance2..8 required")
    norm, e4, e6 = (statistics[..., i] for i in range(3))
    if (
        (norm > 32 * 127**2).any()
        or (e4 > 32 * 225).any()
        or (e6 > 32 * 9).any()
        or (e6 > e4).any()
        or (e4 > norm).any()
    ):
        raise ValueError("integer packet statistics exceed the source domain")
    if allocation not in ("pooled", "cells"):
        raise ValueError("a pooled or independent-cell budget is required")
    cell_norm = norm.astype(np.uint64)
    norm = norm.sum(-1, dtype=np.uint64)
    budget = (norm - (norm + 8191) // 8192) >> (2 * tolerance_bits)
    errors = np.stack((e4, e6, np.zeros_like(e4)), axis=-1).astype(np.int64)
    count = len(norm)
    if allocation == "cells":
        cell_budget = (cell_norm - (cell_norm + 8191) // 8192) >> (2 * tolerance_bits)
        modes = np.full((count, 4), 2, dtype=np.uint8)
        modes[e6 <= cell_budget] = 1
        modes[e4 <= cell_budget] = 0
        return {
            "mode_byte": (modes.astype(np.uint16) << (2 * np.arange(4)))
            .sum(-1)
            .astype(np.uint8),
            "source_code_bytes": (64 + 8 * modes.sum(-1)).astype(np.uint16),
            "increment_squared_codes": np.take_along_axis(
                errors, modes[..., None], axis=-1
            )
            .sum((1, 2))
            .astype(np.uint32),
            "budget_squared_codes": budget.astype(np.uint32),
        }
    energy = np.full((count, 9), 1 << 60, dtype=np.int64)
    tags = np.full((count, 9), 256, dtype=np.uint16)
    energy[:, 0], tags[:, 0] = 0, 0
    for cell in range(4):
        updated = np.full_like(energy, 1 << 60)
        choices = np.full_like(tags, 256)
        states = 2 * cell + 1
        for mode in range(3):
            target = slice(mode, mode + states)
            candidate = energy[:, :states] + errors[:, cell, mode, None]
            candidate_tag = tags[:, :states] | (mode << (2 * cell))
            better = (candidate < updated[:, target]) | (
                (candidate == updated[:, target]) & (candidate_tag < choices[:, target])
            )
            updated[:, target] = np.where(better, candidate, updated[:, target])
            choices[:, target] = np.where(better, candidate_tag, choices[:, target])
        energy, tags = updated, choices
    feasible = energy <= budget[:, None]
    state = feasible.argmax(-1)
    row = np.arange(count)
    return {
        "mode_byte": tags[row, state].astype(np.uint8),
        "source_code_bytes": (64 + 8 * state).astype(np.uint16),
        "increment_squared_codes": energy[row, state].astype(np.uint32),
        "budget_squared_codes": budget.astype(np.uint32),
    }
