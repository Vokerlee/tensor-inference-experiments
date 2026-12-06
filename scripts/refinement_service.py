"""Conditional finite correction service with ordered retirement and W pins.

Ticks are declared abstract time units. The saturated array arrival stream,
vector service rate, context gap and bank-lifetime rule are parameters, not
measured hardware cycles. Common transform/scale/inverse and bank-port service
remain outside this subsystem model.

LOW availability and correction dispatch coincide in this model. Source-side
early correction and actual matrix-pipeline latency require a separate join/
buffering control before interpreting these numbers as hardware requirements.
"""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Configuration:
    array_period_ticks: int = 4
    correction_step_ticks: int = 4
    queue_rows: int = 32
    degree_limit: int = 8
    context_gap_ticks: int = 0
    bank_lifetime: str = "pin"

    def __post_init__(self):
        if (
            any(
                type(v) is not int or v < 1
                for v in (
                    self.array_period_ticks,
                    self.correction_step_ticks,
                    self.queue_rows,
                )
            )
            or type(self.context_gap_ticks) is not int
            or self.context_gap_ticks < 0
            or type(self.degree_limit) is not int
            or self.degree_limit not in (1, 2, 4, 8)
            or self.bank_lifetime not in ("pin", "drain")
        ):
            raise ValueError(
                "positive periods/capacity, declared degree and bank lifetime required"
            )

    @property
    def record_bytes(self):
        # LOW N128 I32, source scale F32, four U32 position tags, U8 count,
        # up to degree_limit pairs of U8 K index and I8 HIGH coefficient.
        return ((512 + 4 + 16 + 1 + 2 * self.degree_limit + 15) // 16) * 16


def simulate(contexts, degrees, configuration):
    if (
        contexts.dtype != np.int32
        or degrees.dtype != np.uint8
        or contexts.ndim != 1
        or degrees.shape != contexts.shape
        or not len(contexts)
        or np.any(contexts < 0)
        or np.any(degrees > configuration.degree_limit)
    ):
        raise ValueError(
            "matching nonempty I32 contexts and bounded U8 correction degrees required"
        )
    pending = deque()
    pins = deque()
    counts = Counter()
    clock = tail = retired = stalls = boundary_stalls = changes = 0
    peak_rows = peak_banks = 0
    previous = None
    for raw_context, raw_degree in zip(contexts, degrees, strict=True):
        context, degree = int(raw_context), int(raw_degree)
        if previous is not None and context != previous:
            changes += 1
            clock += configuration.context_gap_ticks
            if configuration.bank_lifetime == "drain":
                delay = max(0, retired - clock)
                clock += delay
                boundary_stalls += delay
        while pending and pending[0] <= clock:
            pending.popleft()
        if len(pending) == configuration.queue_rows:
            wait = pending[0] - clock
            assert wait > 0
            clock += wait
            stalls += wait
            while pending and pending[0] <= clock:
                pending.popleft()
        while pins and pins[0][0] <= clock:
            _, old = pins.popleft()
            counts[old] -= 1
            if not counts[old]:
                del counts[old]
        if degree:
            tail = max(clock, tail) + degree * configuration.correction_step_ticks
            ready = tail
            pins.append((tail, context))
            counts[context] += 1
        else:
            ready = clock
        retired = max(retired, ready)
        if retired > clock:
            # Even zero-correction rows wait behind earlier corrected rows.
            pending.append(retired)
        peak_rows = max(peak_rows, len(pending))
        peak_banks = max(peak_banks, len(counts) + (context not in counts))
        clock += configuration.array_period_ticks
        previous = context
    baseline = (
        len(degrees) * configuration.array_period_ticks
        + changes * configuration.context_gap_ticks
    )
    finish = max(clock, retired)
    assert peak_rows <= configuration.queue_rows
    return dict(
        array_vectors=len(degrees),
        correction_vectors=int(np.count_nonzero(degrees)),
        correction_steps=int(degrees.astype(np.uint64).sum()),
        context_changes=changes,
        ideal_arrival_ticks=baseline,
        completion_ticks=finish,
        queue_stall_ticks=stalls,
        boundary_drain_ticks=boundary_stalls,
        final_drain_ticks=finish - clock,
        peak_pending_rows=peak_rows,
        reserved_result_queue_bytes=configuration.queue_rows
        * configuration.record_bytes,
        peak_pending_result_bytes=peak_rows * configuration.record_bytes,
        peak_required_weight_banks=peak_banks,
        peak_required_weight_code_and_scale_bytes=peak_banks * (256 * 128 + 128 * 4),
        conditional_completion_ratio=finish / baseline,
    )


def events(case, arrays):
    """Replay the saved batch/panel/K/column/coordinate/window issue order."""
    context_parts, degree_parts = [], []
    planes = [4 * row + column for column in range(4) for row in range(4)]
    for layer_index, layer in enumerate(case["row_trace"]["layers"]):
        start = 0
        for batch in layer["batches"]:
            end = start + batch["windows"]
            for panel in range(4):
                for group_index, group in enumerate(layer["groups"]):
                    degree = arrays[group["arrays"]["selected_degree"]["key"]]
                    live = arrays[group["arrays"]["live"]["key"]]
                    for plane in planes:
                        selected = degree[plane, start:end][live[plane, start:end] != 0]
                        context = (
                            (layer_index * 4 + panel) * 32 + 16 * group_index + plane
                        )
                        context_parts.append(np.full(len(selected), context, np.int32))
                        degree_parts.append(selected)
            start = end
    contexts = np.concatenate(context_parts)
    degrees = np.concatenate(degree_parts)
    assert len(degrees) == case["issued_vectors"]
    assert int(degrees.astype(np.uint64).sum()) == sum(
        l["work"]["padded_vector_correction_steps"] for l in case["layers"]
    )
    return contexts, degrees
