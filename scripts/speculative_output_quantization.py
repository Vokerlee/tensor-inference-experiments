"""Causal speculative POT encoding with exact-bin retirement and priced replay.

This is a numerical/event oracle, not a circuit or an energy estimate. Each
input row is one retired-array output vector. The predictor sees only bins of
previously retired vectors in its declared stream, never future/current amax.
"""

from collections import deque
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Timing:
    cadence: int = 1
    guard_latency: int = 2
    max_latency: int = 7
    encode_latency: int = 1
    replay_interval: int = 1
    retire_interval: int = 1
    raw_capacity: int = 32

    def __post_init__(self):
        if any(value < 1 or not isinstance(value, int) for value in vars(self).values()):
            raise ValueError("positive integer cycle counts/capacity required")


def exponent(values: torch.Tensor, bits: int = 8) -> int:
    """Smallest e with max(abs(x)) <= Q*2**e; zero uses canonical e=0.

    Exact float64 thresholds avoid log/division rounding at FP32 boundaries.
    The declared input domain is finite FP32, including subnormals.
    """
    _validate(values, bits)
    maximum = values.double().abs().max().item()
    if maximum == 0:
        return 0
    limit = (1 << (bits - 1)) - 1
    candidate = math.frexp(maximum)[1] - (bits - 1)
    while maximum > math.ldexp(limit, candidate):
        candidate += 1
    while maximum <= math.ldexp(limit, candidate - 1):
        candidate -= 1
    return candidate


def _validate(values: torch.Tensor, bits: int):
    if (values.dtype != torch.float32 or values.ndim != 1 or not values.numel()
            or not torch.isfinite(values).all() or bits not in (4, 8)):
        raise ValueError("nonempty finite FP32 vector and symmetric INT4/INT8 required")


def encode(values: torch.Tensor, scale_exponent: int, bits: int = 8) -> torch.Tensor:
    _validate(values, bits)
    if not isinstance(scale_exponent, int) or not -160 <= scale_exponent <= 128:
        raise ValueError("scale exponent outside declared FP32 encoding domain")
    limit = (1 << (bits - 1)) - 1
    return torch.round(values.double() / math.ldexp(1., scale_exponent)).clamp(
        -limit, limit).to(torch.int8)


def bin_guard(values: torch.Tensor, predicted: int, bits: int = 8) -> bool:
    """Two constant thresholds plus OR/zero reductions; no max value needed.

    No clipping alone is insufficient: a scale wider than the canonical bin
    changes rounding. Equality at the lower threshold belongs to the lower bin.
    """
    _validate(values, bits)
    if not isinstance(predicted, int) or not -160 <= predicted <= 128:
        raise ValueError("predicted exponent outside declared domain")
    magnitude = values.double().abs()
    if not magnitude.ne(0).any():
        return predicted == 0
    upper = math.ldexp((1 << (bits - 1)) - 1, predicted)
    return bool((magnitude <= upper).all() and (magnitude > upper / 2).any())


def simulate(values: torch.Tensor, streams: list[str], timing: Timing = Timing(),
             *, bits: int = 8, speculative: bool = True,
             seeds: dict[str, int] | None = None) -> tuple[torch.Tensor, dict]:
    """Issue an ordered vector stream with bounded raw storage and FIFO retire.

    Raw values remain until retirement, including hits blocked behind misses.
    One replay engine accepts a vector each replay_interval cycles and needs
    max_latency+encode_latency cycles. Its computation shares no unpriced
    bandwidth with the speculative encoder in this deliberately explicit model.
    Software time does not determine any supplied cycle parameter.
    """
    if (values.dtype != torch.float32 or values.ndim != 2 or min(values.shape) < 1
            or len(streams) != len(values) or any(not isinstance(s, str) for s in streams)):
        raise ValueError("FP32 [vectors, lanes] with one string stream ID per vector required")
    state = dict(seeds or {})
    pending = deque()
    rows, records = [], []
    arrival = next_replay = stalls = peak = misses = 0
    previous_retire = -timing.retire_interval
    speculative_latency = max(timing.guard_latency, timing.encode_latency)

    def drain(now):
        while pending and pending[0][0] <= now:
            _, stream, actual = pending.popleft()
            state[stream] = actual

    for index, (vector, stream) in enumerate(zip(values, streams, strict=True)):
        drain(arrival)
        while len(pending) >= timing.raw_capacity:
            new_arrival = pending[0][0]
            stalls += new_arrival - arrival
            arrival = new_arrival
            drain(arrival)
        predicted = state.get(stream, 0)
        actual = exponent(vector, bits)
        if speculative:
            candidate = encode(vector, predicted, bits)
            hit = bin_guard(vector, predicted, bits)
            assert hit == (predicted == actual)
            if hit:
                encoded = candidate
                ready = arrival + speculative_latency
            else:
                misses += 1
                replay_start = max(arrival + timing.guard_latency, next_replay)
                next_replay = replay_start + timing.replay_interval
                ready = replay_start + timing.max_latency + timing.encode_latency
                encoded = encode(vector, actual, bits)
        else:
            hit = None
            encoded = encode(vector, actual, bits)
            ready = arrival + timing.max_latency + timing.encode_latency
        retire = max(ready, previous_retire + timing.retire_interval)
        previous_retire = retire
        pending.append((retire, stream, actual))
        peak = max(peak, len(pending))
        rows.append(encoded)
        records.append({"index": index, "stream": stream, "arrival": arrival,
                        "retire": retire, "predicted": predicted, "actual": actual,
                        "hit": hit})
        arrival += timing.cadence
    count, lanes = values.shape
    summary = {
        "speculative": speculative, "timing": vars(timing), "bits": bits,
        "vectors": count, "lanes": lanes, "misses": misses,
        "hits": count - misses if speculative else None,
        "stall_cycles": stalls, "last_retirement_cycle": previous_retire,
        "peak_raw_vectors": peak, "peak_raw_payload_bytes": peak * lanes * 4,
        "quantizer_vector_passes": count + misses,
        "max_reduction_vectors": misses if speculative else count,
        "threshold_lane_comparisons": 2 * count * lanes if speculative else 0,
        "records": records,
    }
    return torch.stack(rows), summary
