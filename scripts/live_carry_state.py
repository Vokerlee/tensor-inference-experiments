"""One cold-context sparse correction state, with exact signed transitions.

This is known differential reuse, not a new algebraic identity. Source packets
are selected without weights/products, using only two bounded sparse lists.
The stream is sequential and must start at a cold context. Receiver register,
source-history and dependency service are additional proposed hardware costs.
"""

from dataclasses import dataclass

import numpy as np

DELTA = 128


@dataclass(frozen=True)
class Encoded:
    payload: np.ndarray
    rows: int
    statistics: dict


def difference(current, previous):
    """Merge ordered sparse lists, retaining signed nonzero differences."""
    left = right = comparisons = subtractions = 0
    result = []
    while left < len(current) and right < len(previous):
        comparisons += 1
        i, x = current[left]
        j, y = previous[right]
        if i < j:
            result.append((i, x))
            left += 1
        elif j < i:
            result.append((j, -y))
            right += 1
        else:
            subtractions += 1
            if x != y:
                result.append((i, x - y))
            left += 1
            right += 1
    result.extend(current[left:])
    result.extend((k, -v) for k, v in previous[right:])
    return tuple(result), comparisons, subtractions


def encode(high, formats):
    if (
        high.dtype != np.int8
        or high.ndim != 2
        or min(high.shape) < 1
        or not 1 <= high.shape[1] <= 256
        or formats.dtype != np.uint8
        or formats.shape != (len(high),)
        or np.any(formats > 3)
        or np.any(np.abs(high.astype(np.int16)) > 2)
        or np.any(np.count_nonzero(high, axis=-1) > 4)
    ):
        raise ValueError("degree4 signed HIGH and original byte formats0..3 required")
    previous = None
    payload = bytearray()
    stats = dict(
        rows=len(high),
        baseline_entries=int(np.count_nonzero(high)),
        emitted_entries=0,
        magnitude_three_entries=0,
        shift_add_vector_operations=0,
        direct_rows=0,
        delta_rows=0,
        exact_reuse_rows=0,
        zero_bypass_rows=0,
        source_position_comparisons=0,
        source_coefficient_subtractions=0,
        source_history_write_bytes=0,
        maximum_emitted_coefficient=0,
        maximum_delta_chain=0,
        maximum_rows_since_direct_seed=0,
        proposed_receiver_register_bytes=512,
        proposed_source_history_bytes=16,
    )
    chain = 0
    seed = None
    for row, values in enumerate(high):
        current = tuple((int(k), int(values[k])) for k in np.flatnonzero(values))
        mode = int(formats[row])
        if not current:
            selected = ()
            stats["zero_bypass_rows"] += 1
        else:
            selected = current
            if previous is not None:
                candidate, comparisons, subtractions = difference(current, previous)
                stats["source_position_comparisons"] += comparisons
                stats["source_coefficient_subtractions"] += subtractions
                # HIGH input coefficients are +/-1/2. A delta +/-3 needs
                # two shift-add operations on a simple shift-add receiver.
                # Prefer direct on ties to avoid an unnecessary dependency.
                cost = sum(1 + (abs(value) == 3) for _, value in candidate)
                if cost < len(current):
                    selected = candidate
                    mode |= DELTA
            if mode & DELTA:
                chain += 1
                stats["delta_rows"] += 1
                stats["exact_reuse_rows"] += not selected
            else:
                seed, chain = row, 0
                stats["direct_rows"] += 1
            previous = current
            stats["source_history_write_bytes"] += 2 * len(current) + 1
            stats["maximum_delta_chain"] = max(stats["maximum_delta_chain"], chain)
            stats["maximum_rows_since_direct_seed"] = max(
                stats["maximum_rows_since_direct_seed"], row - seed
            )
        payload.extend((mode, len(selected)))
        for k, value in selected:
            payload.extend((k, value & 255))
            stats["magnitude_three_entries"] += abs(value) == 3
            stats["maximum_emitted_coefficient"] = max(
                stats["maximum_emitted_coefficient"], abs(value)
            )
        stats["emitted_entries"] += len(selected)
        stats["shift_add_vector_operations"] += sum(
            1 + (abs(value) == 3) for _, value in selected
        )
    stats.update(
        encoded_packet_bytes=len(payload),
        baseline_packet_bytes=2 * len(high) + 2 * stats["baseline_entries"],
        rhs_bytes_per_active_n128_bank=128 * stats["emitted_entries"],
        baseline_rhs_bytes_per_active_n128_bank=128 * stats["baseline_entries"],
    )
    return Encoded(np.frombuffer(bytes(payload), dtype=np.uint8), len(high), stats)


def packets(encoded):
    offset = 0
    data = encoded.payload
    if data.dtype != np.uint8 or data.ndim != 1:
        raise ValueError("flat unsigned byte stream required")
    for _ in range(encoded.rows):
        if offset + 2 > data.size:
            raise ValueError("truncated packet header")
        mode, count = map(int, data[offset : offset + 2])
        offset += 2
        if mode & 127 > 3 or count > 4 or offset + 2 * count > data.size:
            raise ValueError("invalid or truncated carry packet")
        entries = []
        for _ in range(count):
            k, raw = map(int, data[offset : offset + 2])
            value = raw if raw < 128 else raw - 256
            if value == 0 or abs(value) > (4 if mode & DELTA else 2):
                raise ValueError("invalid signed packet coefficient")
            if entries and k <= entries[-1][0]:
                raise ValueError("packet indices must increase")
            entries.append((k, value))
            offset += 2
        yield mode, tuple(entries)
    if offset != data.size:
        raise ValueError("trailing packet data")


def decode_high(encoded, width):
    state = np.zeros(width, np.int16)
    valid = False
    rows, formats = [], []
    for mode, entries in packets(encoded):
        result = np.zeros(width, np.int16)
        if mode & DELTA:
            if not valid:
                raise ValueError("delta packet without a direct seed")
            for k, value in entries:
                if k >= width:
                    raise ValueError("packet index outside source width")
                state[k] += value
            result[:] = state
        elif entries:
            state.fill(0)
            for k, value in entries:
                if k >= width:
                    raise ValueError("packet index outside source width")
                state[k] = value
            valid = True
            result[:] = state
        # Empty direct packets bypass the correction, preserving prior state.
        if np.any(np.abs(result) > 2) or np.count_nonzero(result) > 4:
            raise ValueError("reconstructed HIGH is outside original degree4 domain")
        rows.append(result.astype(np.int8))
        formats.append(mode & 127)
    return np.stack(rows), np.array(formats, np.uint8)


def receive(encoded, weights):
    """Execute only emitted signed vector updates, with FP32 integer state.

    This is a fixed-bank numerical reference. Register accesses and target
    issue timing are not measured. No receiving product selects packet modes.
    """
    if (
        weights.dtype != np.int8
        or weights.ndim != 2
        or not 1 <= weights.shape[1] <= 128
    ):
        raise ValueError("fixed signed-byte K/N128 bank required")
    state = np.zeros(weights.shape[-1], np.float32)
    valid = False
    output = []
    maximum = 0
    for mode, entries in packets(encoded):
        if mode & DELTA:
            if not valid:
                raise ValueError("delta packet without a direct seed")
        elif entries:
            state.fill(0)
            valid = True
        else:
            output.append(np.zeros_like(state))
            continue
        for k, value in entries:
            if k >= len(weights):
                raise ValueError("packet index outside fixed weight bank")
            np.add(state, np.float32(value) * weights[k].astype(np.float32), out=state)
            maximum = max(maximum, int(np.abs(state).max(initial=0)))
        output.append(state.copy())
    return np.stack(output), dict(maximum_integer_intermediate=maximum)
