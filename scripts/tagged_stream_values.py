"""Functional value/tag replay of a scheduled HIGH-before-LOW stream.

Dense comparisons elsewhere are offline oracles. Required HIGH and LOW
products here execute after source-only planning. NumPy event dictionaries
represent bounded pipeline occupancy, not a proposed SRAM FIFO or target RTL.
"""

from dataclasses import dataclass

import numpy as np

from high_fifo_reference import plan
from tagged_high_stream import NO_REFERENCE, audit


@dataclass(frozen=True)
class ValueReplay:
    integer: np.ndarray
    output: np.ndarray
    peak_pending_rows: int
    high_products: int
    low_products: int


def replay(source, weights, weight_steps, previous, stream):
    audit(stream)
    rows = len(stream.references)
    if (
        source.mode != "zero-point9-unsigned"
        or source.codes.dtype != np.int32
        or source.codes.ndim != 3
        or source.codes.shape[:2] != (1, rows)
        or np.any((source.codes < 0) | (source.codes > 511))
        or source.centers.dtype != np.int16
        or source.centers.shape != (1, rows)
        or np.any((source.centers < -511) | (source.centers > 0))
        or source.steps.dtype != np.float32
        or source.steps.shape != (1, rows)
        or weights.dtype != np.int8
        or weights.ndim != 2
        or weights.shape[0] != source.codes.shape[-1]
        or not 1 <= weights.shape[1] <= 128
        or weight_steps.dtype != np.float32
        or weight_steps.shape != (weights.shape[1],)
        or (previous is not None) != stream.contract.previous_partial
        or previous is not None
        and (previous.dtype != np.float32 or previous.shape != (rows, weights.shape[1]))
    ):
        raise ValueError("matching affine9/W8 stream, scales and FP32 partial required")
    decision = plan((source.codes[0] >> 8).astype(np.uint8), degree_limit=0)
    if tuple(map(int, decision.references)) != stream.references:
        raise ValueError("stream references differ from the actual source decisions")
    effective = decision.schedule.high
    centers = source.centers[0].astype(np.int32) + 256 * (
        decision.schedule.complements.astype(np.int32)
    )
    sums = weights.sum(axis=0, dtype=np.int64)
    bank = weights.astype(np.int64)
    output = np.empty((rows, weights.shape[1]), np.float32)
    integer = np.empty((rows, weights.shape[1]), np.int32)
    high_operand = None
    pending = {}
    peak = high_products = low_products = 0
    arrivals = {
        packet.issue + stream.contract.array_latency: packet
        for packet in stream.packets
    }
    writes = dict(stream.writes)
    for time in sorted(set(arrivals) | set(writes)):
        if time in writes:
            row = writes[time]
            output[row] = pending.pop(row)
        if time not in arrivals:
            continue
        packet = arrivals[time]
        row = packet.row
        if packet.high:
            high_operand = effective[row].astype(np.int64) @ bank
            assert np.all((high_operand >= -32768) & (high_operand <= 32767))
            high_products += 1
            continue
        value = (source.codes[0, row] & 255).astype(np.int64) @ bank
        low_products += 1
        value += int(centers[row]) * sums
        if stream.references[row] != NO_REFERENCE:
            assert high_operand is not None
            value += 256 * high_operand
        assert np.all(np.abs(value) < 2**24)
        integer[row] = value.astype(np.int32)
        # Sample H at LOW acceptance. The resulting immutable pipeline value
        # does not alias H when a later HIGH overwrites its operand latch.
        scaled = np.multiply(
            value.astype(np.float32), source.steps[0, row], dtype=np.float32
        )
        scaled = np.multiply(scaled, weight_steps, dtype=np.float32)
        old = previous[row] if previous is not None else np.zeros_like(scaled)
        pending[row] = np.add(old, scaled, dtype=np.float32)
        peak = max(peak, len(pending))
    assert not pending
    assert peak <= stream.summary["postprocessor_vector_slot_envelope"]
    return ValueReplay(integer, output, peak, high_products, low_products)
