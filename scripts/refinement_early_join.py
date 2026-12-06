"""No-backpressure state requirements for source-early HIGH correction.

Source dispatch, serial vector service and a fixed-latency LOW pipeline run in
parallel. Infinite holding capacity is an explicit analysis assumption: measured
peak intervals state the storage needed to support the declared arrival stream,
not the throughput of a finite physical accelerator.
"""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Configuration:
    array_period_ticks: int = 4
    correction_step_ticks: int = 4
    low_latency_ticks: int = 0
    context_gap_ticks: int = 0
    degree_limit: int = 8

    def __post_init__(self):
        if (
            any(
                type(v) is not int or v < 1
                for v in (self.array_period_ticks, self.correction_step_ticks)
            )
            or any(
                type(v) is not int or v < 0
                for v in (self.low_latency_ticks, self.context_gap_ticks)
            )
            or type(self.degree_limit) is not int
            or self.degree_limit not in (1, 2, 4, 8)
        ):
            raise ValueError(
                "positive service periods, nonnegative latency/gap and degree limit required"
            )


def interval_peak(starts, ends, weights=None):
    """Half-open intervals: completions release state before same-time arrivals."""
    if starts.shape != ends.shape or starts.ndim != 1 or np.any(ends < starts):
        raise ValueError("matching nonnegative-duration intervals required")
    if weights is None:
        weights = np.ones(len(starts), np.int64)
    if weights.shape != starts.shape or np.any(weights < 0):
        raise ValueError("matching nonnegative interval weights required")
    live = ends > starts
    starts, ends, weights = starts[live], ends[live], weights[live]
    if not len(starts):
        return 0
    first = np.argsort(starts, kind="stable")
    last = np.argsort(ends, kind="stable")
    beginnings = starts[first]
    completions = ends[last]
    entered = np.cumsum(weights[first], dtype=np.int64)
    removed = np.concatenate(
        (np.zeros(1, np.int64), np.cumsum(weights[last], dtype=np.int64))
    )
    released = np.searchsorted(completions, beginnings, side="right")
    return int(np.max(entered - removed[released]))


def timelines(contexts, degrees, configuration):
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
            "matching nonempty I32 contexts and bounded U8 degrees required"
        )
    changes = np.concatenate(
        (np.zeros(1, np.int64), (contexts[1:] != contexts[:-1]).astype(np.int64))
    )
    arrivals = (
        np.arange(len(degrees), dtype=np.int64) * configuration.array_period_ticks
    )
    arrivals += np.cumsum(changes) * configuration.context_gap_ticks
    low = arrivals + configuration.low_latency_ticks
    high = arrivals.copy()
    tail = 0
    for i in np.flatnonzero(degrees):
        tail = (
            max(int(arrivals[i]), tail)
            + int(degrees[i]) * configuration.correction_step_ticks
        )
        high[i] = tail
    retirement = np.maximum.accumulate(np.maximum(low, high))
    return arrivals, low, high, retirement


def pinned_context_peak(contexts, starts, ends, selected):
    pending = deque()
    references = Counter()
    peak = 0
    for context, start, end, live in zip(contexts, starts, ends, selected, strict=True):
        context, start, end = int(context), int(start), int(end)
        while pending and pending[0][0] <= start:
            _, old = pending.popleft()
            references[old] -= 1
            if not references[old]:
                del references[old]
        if live:
            pending.append((end, context))
            references[context] += 1
        peak = max(peak, len(references) + (context not in references))
    return peak


def project(contexts, degrees, configuration):
    arrivals, low, high, retirement = timelines(contexts, degrees, configuration)
    selected = degrees > 0
    early = selected & (high < low)
    low_peak = interval_peak(low, retirement)
    early_peak = interval_peak(high[early], low[early])
    combined_peak = interval_peak(
        np.concatenate((low, high[early])), np.concatenate((retirement, low[early]))
    )
    packets = interval_peak(arrivals[selected], high[selected])
    row_copy_weights = 128 * degrees[selected].astype(np.int64)
    copied_rows = interval_peak(arrivals[selected], high[selected], row_copy_weights)
    banks = pinned_context_peak(contexts, arrivals, high, selected)
    ideal = max(int(arrivals[-1]) + configuration.array_period_ticks, int(low[-1]))
    finish = max(
        int(arrivals[-1]) + configuration.array_period_ticks, int(retirement[-1])
    )
    steps = int(degrees.astype(np.uint64).sum())
    packet_bytes = ((16 + 4 + 1 + 2 * configuration.degree_limit + 15) // 16) * 16
    return dict(
        array_vectors=len(degrees),
        correction_vectors=int(selected.sum()),
        correction_steps=steps,
        context_changes=int(np.count_nonzero(contexts[1:] != contexts[:-1])),
        ideal_pipeline_ticks=ideal,
        completion_ticks=finish,
        conditional_completion_ratio=finish / ideal,
        peak_waiting_low_vectors=low_peak,
        peak_ready_high_vectors=early_peak,
        peak_combined_held_vectors=combined_peak,
        peak_combined_vector_payload_bytes=512 * combined_peak,
        peak_outstanding_correction_packets=packets,
        declared_packet_bytes=packet_bytes,
        peak_packet_state_bytes=packets * packet_bytes,
        peak_required_full_weight_banks=banks,
        peak_pinned_weight_code_bytes=32768 * banks,
        peak_bank_code_and_scale_bytes=(32768 + 512) * banks,
        alternative_peak_copied_weight_row_bytes=copied_rows,
        alternative_weight_row_copy_write_bytes=128 * steps,
        alternative_weight_row_copy_read_bytes=128 * steps,
        ordinary_correction_weight_row_read_bytes=128 * steps,
        maximum_low_retirement_delay_ticks=int((retirement - low).max()),
        combined_vector_payload_exceeds_result_2mib=512 * combined_peak > 2 * 1024**2,
        pinned_bank_payload_exceeds_shared_arg_2mib=(32768 + 512) * banks > 2 * 1024**2,
    )


def project_layers(contexts, degrees, configuration, *, contexts_per_layer=128):
    """Drain each materialized selected layer before the next source is available.

    The saved six-layer receiver assigns128 distinct weight contexts per layer.
    Streaming/fused inter-layer schedules require separate dependency/halo proof.
    """
    if type(contexts_per_layer) is not int or contexts_per_layer < 1:
        raise ValueError("positive explicit weight-context partition required")
    if not len(contexts):
        raise ValueError("nonempty selected layer stream required")
    partitions = contexts // contexts_per_layer
    if np.any(partitions[1:] < partitions[:-1]):
        raise ValueError("selected layers must occur in causal contiguous order")
    boundaries = np.concatenate(
        ([0], np.flatnonzero(partitions[1:] != partitions[:-1]) + 1, [len(contexts)])
    )
    layers = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        layers.append(
            dict(
                layer_index=int(partitions[start]),
                result=project(contexts[start:end], degrees[start:end], configuration),
            )
        )
    results = [layer["result"] for layer in layers]
    total = {}
    for field in results[0]:
        values = [result[field] for result in results]
        if field == "conditional_completion_ratio":
            continue
        if (
            field.startswith("peak_")
            or field.startswith("alternative_peak_")
            or field.startswith("maximum_")
        ):
            total[field] = max(values)
        elif field.endswith("_exceeds_result_2mib") or field.endswith(
            "_exceeds_shared_arg_2mib"
        ):
            total[field] = any(values)
        elif field == "declared_packet_bytes":
            assert len(set(values)) == 1
            total[field] = values[0]
        else:
            total[field] = sum(values)
    total["conditional_completion_ratio"] = (
        total["completion_ticks"] / total["ideal_pipeline_ticks"]
    )
    return dict(
        composition="sum of selected materialized layers, fully drained between sources",
        result=total,
        layers=layers,
    )
