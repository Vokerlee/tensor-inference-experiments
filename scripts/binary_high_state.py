"""Current-row binary HIGH execution with one fixed-bank retained sum.

The nine-bit affine quantizer is unchanged. Choose sparse updates, dense HIGH
matmul or a bounded signed difference using only source bits. Required dense
products execute AFTER the source choice, never to choose it. This is a
numerical/reference work model, not measured target registers or scheduling.
"""

from dataclasses import dataclass

import numpy as np

ZERO, SPARSE, DENSE, DELTA = range(4)


@dataclass(frozen=True)
class Schedule:
    high: np.ndarray
    complements: np.ndarray
    routes: np.ndarray
    updates: tuple
    statistics: dict


def prepare(high, *, tail_complement=False, live=True, degree_limit=4, delta_limit=None):
    if (
        high.dtype != np.uint8
        or high.ndim != 2
        or min(high.shape) < 1
        or not 1 <= high.shape[0] <= 128
        or not 8 <= high.shape[1] <= 256
        or high.shape[1] % 8
        or np.any(high > 1)
    ):
        raise ValueError("aligned binary HIGH rows, M<=128/K<=256 required")
    if type(tail_complement) is not bool or type(live) is not bool:
        raise ValueError("boolean representation/reuse controls required")
    if type(degree_limit) is not int or degree_limit not in (0, 1, 2, 4):
        raise ValueError("declared update limit0/1/2/4 required")
    delta_limit = degree_limit if delta_limit is None else delta_limit
    if type(delta_limit) is not int or delta_limit not in (0, 1, 2, 4):
        raise ValueError("declared delta limit0/1/2/4 required")
    degree = high.sum(axis=-1)
    complements = (
        ((high.shape[-1] - degree <= 4) & (degree > 4)).astype(np.uint8)
        if tail_complement
        else np.zeros(len(high), np.uint8)
    )
    effective = high.astype(np.int8) - complements[:, None].astype(np.int8)
    routes = np.zeros(len(high), np.uint8)
    updates = []
    previous = None
    stats = dict(
        rows=len(high),
        baseline_dense_vectors=0,
        baseline_sparse_steps=0,
        dense_vectors=0,
        direct_sparse_steps=0,
        delta_steps=0,
        delta_rows=0,
        exact_reuse_rows=0,
        zero_rows=0,
        source_xor_bits=0,
        source_signed_transition_tests=0,
        source_polarity_reject_rows=0,
        tail_complement_rows=int(complements.sum()),
        additional_zero_tail_observations=int(high.size) if tail_complement else 0,
        source_history_write_bytes=0,
        baseline_proposed_packet_bytes=0,
        proposed_packet_bytes=0,
        maximum_delta_chain=0,
        maximum_source_history_bytes=(
            (high.shape[-1] // 8 + int(tail_complement)) if live else 0
        ),
        maximum_receiver_fp32_register_bytes=512 if live else 0,
        minimum_exact_int16_state_payload_bytes=256,
    )
    chain = 0
    previous_complement = 0
    for row, current in enumerate(effective):
        indices = np.flatnonzero(current)
        degree = len(indices)
        baseline = ZERO if degree == 0 else SPARSE if degree <= degree_limit else DENSE
        stats["baseline_dense_vectors"] += baseline == DENSE
        stats["baseline_sparse_steps"] += degree if baseline == SPARSE else 0
        baseline_bytes = (
            1
            if baseline == ZERO
            else 2 + degree if baseline == SPARSE else 1 + high.shape[-1] // 8
        )
        stats["baseline_proposed_packet_bytes"] += baseline_bytes
        selected = (
            tuple((int(k), int(current[k])) for k in indices)
            if baseline == SPARSE
            else ()
        )
        route = baseline
        same_polarity = int(complements[row]) == previous_complement
        if live and degree and previous is not None and not same_polarity:
            # Opposite uniform signs cannot cancel nonzero positions.
            # Their delta support is the union, at least the direct degree.
            stats["source_polarity_reject_rows"] += 1
        if live and degree and previous is not None and same_polarity:
            difference = current.astype(np.int16) - previous
            changed = np.flatnonzero(difference)
            field = (
                "source_xor_bits"
                if int(complements[row]) == previous_complement
                else "source_signed_transition_tests"
            )
            stats[field] += high.shape[-1]
            if len(changed) <= delta_limit and len(changed) < degree:
                route = DELTA
                selected = tuple((int(k), int(difference[k])) for k in changed)
        if route == DELTA:
            stats["delta_rows"] += 1
            stats["delta_steps"] += len(selected)
            stats["exact_reuse_rows"] += not selected
            chain += 1
            # One mode byte, count byte, byte indices and one sign bitmap.
            packet_bytes = 2 + len(selected) + int(bool(selected))
        else:
            stats["dense_vectors"] += route == DENSE
            stats["direct_sparse_steps"] += degree if route == SPARSE else 0
            stats["zero_rows"] += route == ZERO
            packet_bytes = baseline_bytes
            if degree:
                chain = 0
        routes[row] = route
        updates.append(selected)
        stats["maximum_delta_chain"] = max(stats["maximum_delta_chain"], chain)
        stats["proposed_packet_bytes"] += packet_bytes
        if degree and live:
            previous = current.astype(np.int16)
            previous_complement = int(complements[row])
            stats["source_history_write_bytes"] += high.shape[-1] // 8 + int(
                tail_complement
            )
    return Schedule(effective, complements, routes, tuple(updates), stats)


def execute(schedule, weights):
    """Fixed W8/N128 numerical replay, with exact INT16 retained state.

    Raw updates keep a binary mask. Complemented rows have at most four
    negative terms; same-polarity partial transitions have at most eight.
    Opposite polarities reseed directly. Thus every intermediate fits INT16.
    Dense seeds model required HIGH work, not additional controller products.
    """
    if (
        weights.dtype != np.int8
        or weights.ndim != 2
        or weights.shape[0] != schedule.high.shape[-1]
        or not 1 <= weights.shape[-1] <= 128
    ):
        raise ValueError("fixed matching signed-byte K/N128 bank required")
    state = np.zeros(weights.shape[-1], np.int16)
    valid = False
    output = np.zeros((len(schedule.routes), weights.shape[-1]), np.float32)
    for row, route in enumerate(schedule.routes):
        if route == ZERO:
            continue
        if route == DENSE:
            state[:] = (
                schedule.high[row].astype(np.float32) @ weights.astype(np.float32)
            ).astype(np.int16)
            valid = True
        else:
            if route == SPARSE:
                state.fill(0)
                valid = True
            elif route == DELTA:
                if not valid:
                    raise ValueError("delta route without a seed")
            else:
                raise ValueError("unknown HIGH route")
            for k, sign in schedule.updates[row]:
                # Offline range check; not additional deployed decision work.
                wide = state.astype(np.int32) + sign * weights[k].astype(np.int32)
                assert np.all((wide >= -32768) & (wide <= 32767))
                np.add(state, np.int16(sign) * weights[k].astype(np.int16), out=state)
        output[row] = state.astype(np.float32)
    return output
