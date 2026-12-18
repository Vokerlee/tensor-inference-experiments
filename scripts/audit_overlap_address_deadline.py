"""Price exact scalar ambiguity reduction from scheduled equal-code address reads."""

import argparse
import gzip
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from audit_convolution_overlap_error import (
    BITS, CONTRAST, DIRECT, FILTER, TILES, TRANSFORM, direct_output,
    fixed_padding, forward, get_weights, quantize, winograd_output,
)
from learned_wan_receiver_admission import PROTOCOL, SOURCE_UNIT, files, wan_sources


HORIZONS = (2, 3, 5)
RATES = (1, 4, 16, 64)
BUDGETS = (4, 16, 64, 256)
CHANNEL = 0


@dataclass(frozen=True)
class Swap:
    tap: int
    left: int
    right: int
    delta: float
    raw_slots: tuple[int, ...]
    plane_slots: tuple[int, ...]


def best_stream(observations, horizon, rate, limit):
    """Maintain an extendable maximum-weight set using augmenting paths."""
    chosen = []
    calendar = [[] for _ in range(horizon+1)]

    def insert(query, visited):
        _, ready = observations[query]
        for tick in ready:
            if tick <= horizon and tick not in visited and len(calendar[tick]) < rate:
                calendar[tick].append(query)
                return True
        for tick in ready:
            if tick > horizon or tick in visited:
                continue
            visited.add(tick)
            for index, previous in enumerate(calendar[tick]):
                if insert(previous, visited):
                    calendar[tick][index] = query
                    return True
        return False

    priority = sorted(range(len(observations)), key=lambda index: -observations[index][0])
    for query in priority:
        if len(chosen) == limit:
            break
        if observations[query][0] > 0 and insert(query, set()):
            chosen.append(query)
    assert sorted(query for tick in calendar for query in tick) == sorted(chosen)
    return chosen, calendar


def oracle_frontiers(swaps, mode):
    """Compare streamed requests with an ideal retained observation store."""
    total = sum(abs(s.delta) for s in swaps)
    variants = {}
    for location in (("raw",) if mode == "direct" else ("raw", "plane")):
        observations = [
            (abs(s.delta), s.raw_slots if location == "raw" else s.plane_slots)
            for s in swaps
        ]
        for horizon in HORIZONS:
            eligible = [weight for weight, ticks in observations if ticks and ticks[0] <= horizon]
            sorted_weights = sorted(eligible, reverse=True)
            result = dict(never_ready=len(swaps)-len(eligible),
                          late_weight=total-sum(eligible),
                          retained={str(cap): sum(sorted_weights[:cap]) for cap in BUDGETS},
                          streamed={})
            for rate in RATES:
                chosen, calendar = best_stream(observations, horizon, rate, max(BUDGETS))
                gains = [observations[index][0] for index in chosen]
                assert all(len(tick) <= rate for tick in calendar)
                assert all(tick in observations[query][1] for tick, queries in enumerate(calendar)
                           for query in queries)
                result["streamed"][str(rate)] = dict(
                    weights={str(cap): sum(gains[:cap]) for cap in BUDGETS},
                    occupancy=[len(tick) for tick in calendar],
                )
            variants[f"{location}/{horizon}"] = result
    return variants


def fixed_raw_addresses(coefficient):
    """Compile frame-local addresses using only the fixed receiver."""
    raw = np.abs(coefficient).reshape(6, -1)
    order = np.argsort(-raw, axis=-1, kind="stable")
    ranks = np.argsort(order, axis=-1).reshape(coefficient.shape)
    return ranks


def fixed_frontiers(swaps, ranks):
    result = {}
    for rate in RATES:
        observed = np.zeros(6)
        for swap in swaps:
            first = next((tick for tick in swap.raw_slots
                          if min(ranks[tick, swap.tap, swap.left], ranks[tick, swap.tap, swap.right]) < rate),
                         None)
            if first is not None:
                observed[first] += abs(swap.delta)
        cumulative = np.cumsum(observed)
        result[str(rate)] = {str(horizon): float(cumulative[horizon]) for horizon in HORIZONS}
    return result


def readout_coefficients(weights):
    coefficient = np.zeros((6, weights.shape[1], weights.shape[-1]))
    for output, frames in enumerate(DIRECT):
        np.add.at(coefficient, frames, CONTRAST[output]*weights[:, :, CHANNEL])
    return coefficient


def pairs_from_codes(raw, direct, planes, quantized, coefficient, mode):
    raw_view = raw.transpose(1, 2, 0)
    plane_view = planes.transpose(2, 3, 0, 1)
    direct_signature = direct.transpose(1, 2, 0)
    plane_signature = quantized.transpose(2, 3, 0, 1)
    coefficient = coefficient.transpose(1, 2, 0)
    ready = np.max(np.where(TRANSFORM[None] != 0, TILES[:, None, :], -1), axis=-1)
    swaps = []
    for tap, samples in enumerate(raw_view):
        groups = {}
        for lane in range(len(samples)):
            if mode == "direct":
                signature = tuple(direct_signature[tap, lane])
            elif mode == "winograd":
                signature = tuple(plane_signature[tap, lane].flat)
            else:
                signature = (*direct_signature[tap, lane], *plane_signature[tap, lane].flat)
            groups.setdefault(signature, []).append(lane)
        for group in groups.values():
            for left, right in zip(group[::2], group[1::2]):
                difference = samples[left]-samples[right]
                delta = float((coefficient[tap, left]-coefficient[tap, right]) @ difference)
                if delta == 0:
                    continue
                raw_slots = tuple(int(index) for index in np.flatnonzero(difference))
                changed = plane_view[tap, left] != plane_view[tap, right]
                plane_slots = tuple(sorted(set(int(index) for index in ready[changed])))
                assert raw_slots and plane_slots
                swaps.append(Swap(tap, left, right, delta, raw_slots, plane_slots))
    return swaps


def verify_extrema(swaps, raw, direct, quantized, weights, win_weights, bits, mode):
    direct_candidate = direct_output(direct[DIRECT], weights)
    win_candidate = winograd_output(quantized, win_weights)
    reference = direct_output(raw[DIRECT], weights)
    candidate = direct_candidate if mode == "direct" else win_candidate
    error = float(CONTRAST @ (candidate[:, CHANNEL]-reference[:, CHANNEL]))
    width = sum(abs(s.delta) for s in swaps)
    identity = np.broadcast_to(np.arange(raw.shape[-1]), raw.shape[1:])
    extrema = []
    for direction in (-1, 1):
        chosen = [s for s in swaps if s.delta*direction > 0]
        permutation = identity.copy()
        for s in chosen:
            permutation[s.tap, s.left], permutation[s.tap, s.right] = s.right, s.left
        alternate = np.take_along_axis(raw, permutation[None], axis=-1)
        if mode in ("direct", "joint"):
            np.testing.assert_array_equal(quantize(alternate, bits), direct)
        if mode in ("winograd", "joint"):
            np.testing.assert_array_equal(quantize(forward(alternate[TILES], TRANSFORM), bits), quantized)
        other = direct_output(alternate[DIRECT], weights)
        observed = float(CONTRAST @ (candidate[:, CHANNEL]-other[:, CHANNEL]))
        np.testing.assert_allclose(observed, error+sum(s.delta for s in chosen), rtol=2e-10, atol=1e-12)
        extrema.append(observed)
    np.testing.assert_allclose(extrema[1]-extrema[0], width, rtol=2e-10, atol=1e-12)
    return dict(observed=error, extrema=extrema, width=width)


def compare(raw, weights):
    planes = forward(raw[TILES], TRANSFORM)
    coefficient = readout_coefficients(weights)
    ranks = fixed_raw_addresses(coefficient)
    win_weights = np.einsum("pd,dknc->pknc", FILTER, weights, optimize=True)
    by_width = {}
    for bits in BITS:
        direct = quantize(raw, bits)
        quantized = quantize(planes, bits)
        results = {}
        for mode in ("direct", "winograd", "joint"):
            swaps = pairs_from_codes(raw, direct, planes, quantized, coefficient, mode)
            oracle = oracle_frontiers(swaps, mode)
            fixed = fixed_frontiers(swaps, ranks)
            for horizon, rate in product(HORIZONS, RATES):
                if (horizon+1)*rate <= max(BUDGETS):
                    cap = oracle[f"raw/{horizon}"]["streamed"][str(rate)]["weights"][str(max(BUDGETS))]
                    assert fixed[str(rate)][str(horizon)] <= cap + 1e-12
            results[mode] = dict(
                active_pairs=len(swaps),
                bound=verify_extrema(swaps, raw, direct, quantized, weights, win_weights, bits, mode),
                queries=oracle,
                fixed_queries=fixed,
            )
        by_width[str(bits)] = results
    return by_width


def controls():
    tested = 0
    domains = ((0,), (1,), (2,), (0, 2), (0, 1, 2))
    for options in product(domains, repeat=4):
        observations = list(zip((5., 4., 3., 1.), options, strict=True))
        for horizon, rate, budget in product((1, 2), (1, 2), (1, 3)):
            maximum = 0.
            for count in range(1, budget+1):
                for indices in combinations(range(len(options)), count):
                    for placement in product(*(options[i] for i in indices)):
                        if max(placement) <= horizon and max(placement.count(tick) for tick in placement) <= rate:
                            maximum = max(maximum, sum(observations[i][0] for i in indices))
                            break
            chosen, calendar = best_stream(observations, horizon, rate, budget)
            assert all(len(slot) <= rate for slot in calendar)
            assert all(tick in options[i] for tick, indices in enumerate(calendar) for i in indices)
            assert sum(observations[i][0] for i in chosen) == maximum
            tested += 1
    return tested


def study():
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    frozen = files(spec)
    payload = gzip.decompress(frozen[spec["capture"] + "/report.json.gz"])
    capture = json.loads(payload)["calls"]
    bank = json.loads(gzip.decompress(frozen[spec["weights"] + "/report.json.gz"]))
    assert bank["capture_sha256"] == sha256(payload).hexdigest()
    rows, cached = [], {}
    for layer, call_number in spec["pairs"]:
        call = capture[call_number]
        weight_record = bank["layers"][layer]
        assert call["layer"] == weight_record["layer"]
        if layer not in cached:
            data = frozen[spec["weights"] + "/" + weight_record["file"]]
            assert sha256(data).hexdigest() == weight_record["sha256"]
            cached[layer] = get_weights(data, spec["outputs"])
        weights = cached[layer]
        arrays = frozen[spec["capture"] + "/" + call["arrays"]]
        assert sha256(arrays).hexdigest() == call["arrays_sha256"]
        first, second = {}, {}
        for pair, location, frames in wan_sources(arrays, spec["positions"]):
            (first if pair == 0 else second)[location] = frames
        assert first.keys() == second.keys()
        for location, frames in first.items():
            sequel = second[location]
            assert frames[2:] == sequel[:2]
            raw = np.ldexp(np.asarray(frames+sequel[2:], dtype=float), SOURCE_UNIT)
            assert not np.any(raw[~fixed_padding(call, location)])
            rows.append(dict(call=call_number, layer=layer, position=location,
                             widths=compare(raw, weights)))
    assert len(rows) == 12
    return dict(protocol=sha256(protocol).hexdigest(), controls=controls(), records=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = study()
    args.output.mkdir(parents=True, exist_ok=True)
    data = json.dumps(result, indent=2, allow_nan=False).encode() + b"\n"
    (args.output / "report.json.gz").write_bytes(gzip.compress(data, mtime=0))
    print("verified exact matching controls", result["controls"], "matched adjacent-tile regions",
          len(result["records"]))


if __name__ == "__main__":
    main()
