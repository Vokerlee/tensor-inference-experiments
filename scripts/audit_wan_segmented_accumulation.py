"""Replay scaled integer partials and FP32 accumulation on learned Wan tiles."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from typing import NamedTuple

from audit_convolution_packet_exactness import nearest_even, source_codes
from audit_convolution_shared_rhs import chunks, scaled_integer
from audit_learned_wan_rhs_scales import (
    CHANNELS, PANEL, PROTOCOL, TAPS, load, load_weights, outputs, powers,
    prepared_sources, prepared_weights, source_tiles,
)
from conv_lattice_promotion import UNIT
from lowbit_convolution_vector_contract import AT, BT


GRID = -64
GROUP = 32


class Partial(NamedTuple):
    coefficients: tuple[int, ...]
    bounds: tuple[int, ...]
    exponents: tuple[int, ...]
    peak: int


def scaled(value, exponent):
    return scaled_integer(value, GRID - exponent)


def round32(value):
    drop = max(0, abs(value).bit_length() - 24)
    step = 1 << drop
    rounded = nearest_even(value, step) * step
    assert not rounded or abs(rounded).bit_length() - 1 + GRID <= 127
    return rounded


def serial32(values):
    result = 0
    for value in values:
        result = round32(result + value)
    return result


def balanced32(values):
    while len(values) > 1:
        values = [round32(sum(block)) for block in chunks(values, 2)]
    return values[0]


def signed_width(magnitude):
    return magnitude.bit_length() + 1


def interval_width(low, high):
    return max(0, high, -low - 1).bit_length() + 1


def quantized(raw):
    codes, decoded, exponents = [], [], []
    for block in chunks(raw, GROUP):
        narrow, step = source_codes(block)
        codes.extend(narrow)
        decoded.extend(tuple(value * step for value in channel) for channel in narrow)
        exponents.append(step.bit_length() - 1 + UNIT)
    return codes, decoded, exponents


def rhs_cache(kernels):
    prepared = tuple(chunks(column, GROUP) for column in kernels)
    return prepared, tuple(tuple(sum(map(abs, block)) for block in column) for column in prepared)


def partials(values, bank, weight_exponents, activation_exponents, route_counts):
    weights, l1 = bank
    result = []
    for g, (block, a) in enumerate(zip(chunks(values, GROUP), activation_exponents, strict=True)):
        peak = max(map(abs, block))
        assert peak <= 14
        route_counts["activation_segments"] += 1
        route_counts["segments_needing_wider_than_int4"] += peak > 7
        bound = tuple(peak * column[g] for column in l1)
        coefficient = tuple(sum(x * w for x, w in zip(block, column[g], strict=True)) for column in weights)
        assert all(abs(q) <= b <= GROUP * 14 * 127 for q, b in zip(coefficient, bound, strict=True))
        result.append(Partial(coefficient, bound, tuple(a + e for e in weight_exponents), peak))
    return tuple(result)


def build_streams(codes, exponents, banks, w_exponents, transformed_headers, counts):
    direct, temporal = prepared_sources(codes)
    direct_banks, temporal_banks = banks
    streams = {"im2col": [[], []], "winograd": [[], []]}
    for tap in range(TAPS):
        for output, dt in product(range(2), range(3)):
            weights = direct_banks[tap][dt]
            block = partials(direct[tap][output + dt], weights, w_exponents[tap], exponents, counts["im2col"])
            streams["im2col"][output].append((block, 1))
        for plane in range(4):
            weights = temporal_banks[tap][plane]
            scale = tuple(w + h - 1 for w, h in zip(w_exponents[tap], transformed_headers[tap][plane], strict=True))
            block = partials(temporal[tap][plane], weights, scale, exponents, counts["winograd"])
            for output in range(2):
                coefficient = AT[output][plane]
                if coefficient:
                    streams["winograd"][output].append((block, coefficient))
    return streams


def raw_phase_descriptors(kernels, headers):
    descriptors = []
    for tap, codes in enumerate(kernels):
        outputs = []
        for axis in AT:
            lanes = []
            for n in range(CHANNELS):
                frame_coefficients = [[0] * CHANNELS for _ in BT]
                prefixes = []
                for plane, sign in enumerate(axis):
                    if not sign:
                        continue
                    for frame, factor in enumerate(BT[plane]):
                        if factor:
                            delta = sign * factor * (1 << headers[tap][plane][n])
                            frame_coefficients[frame] = [value + delta * weight for value, weight in
                                                         zip(frame_coefficients[frame], codes[plane][n], strict=True)]
                    bins = [[sum(map(abs, block)) for block in chunks(frame, GROUP)]
                            for frame in frame_coefficients]
                    prefixes.append(tuple(zip(*bins, strict=True)))
                lanes.append(prefixes)
            outputs.append(lanes)
        descriptors.append(outputs)
    return descriptors


def raw_peaks(codes):
    return [tuple(tuple(max(abs(ch[frame * TAPS + tap]) for ch in block) for frame in range(4))
                  for block in chunks(codes, GROUP)) for tap in range(TAPS)]


def raw_calendar(phases, group_major):
    groups = len(phases[0])
    current = [0] * groups
    former = 0
    ceilings = []
    order = ((p, g) for g, p in product(range(groups), range(len(phases)))) if group_major else product(range(len(phases)), range(groups))
    for plane, group in order:
        value = phases[plane][group]
        former += value - current[group]
        current[group] = value
        ceilings.append(former)
    assert former == sum(phases[-1])
    return ceilings


def raw_phase_limits(descriptors, peaks, e_source, e_weight, time, lane):
    before = 0
    plane_major, group_major = [], []
    for tap, values in enumerate(descriptors):
        phases = [tuple(scaled(sum(a * b for a, b in zip(state, peak, strict=True)), scale + e_weight[tap][lane] - 1)
                        for state, peak, scale in zip(phase, peaks[tap], e_source, strict=True))
                  for phase in values[time][lane]]
        plane_major.extend(before + bound for bound in raw_calendar(phases, False))
        group_major.extend(before + bound for bound in raw_calendar(phases, True))
        before += sum(phases[-1])
    return plane_major, group_major


def checked_prefixes(values, ceiling):
    running = 0
    for value, bound in zip(values, ceiling, strict=True):
        running += value
        assert abs(running) <= bound
    return running


def measured_panel(output, begin, counts, time, raw=None):
    packets = defaultdict(list)
    local_headers = [min(partial.exponents[n] for parts, _ in output for partial in parts)
                     for n in range(begin, begin + PANEL)]
    common = min(local_headers)
    assert common >= GRID
    widest_actual = widest_bound = widest_common = widest_format = widest_raw_plane = widest_raw_group = 0
    for n, header in zip(range(begin, begin + PANEL), local_headers, strict=True):
        groups = [tuple(scaled(sign * part.coefficients[n], part.exponents[n]) for part in parts)
                  for parts, sign in output]
        terms = [value for group in groups for value in group]
        magnitude_bound = sum(scaled(part.bounds[n], part.exponents[n]) for parts, _ in output for part in parts)
        format_bound = sum(scaled(part.peak * GROUP * 127, part.exponents[n])
                           for parts, _ in output for part in parts)
        total = low = high = 0
        for value in terms:
            total += value
            low, high = min(low, total), max(high, total)
        required = interval_width(low >> (header - GRID), high >> (header - GRID))
        sufficient = signed_width(magnitude_bound >> (header - GRID))
        common_width = signed_width(magnitude_bound >> (common - GRID))
        format_width = signed_width(format_bound >> (header - GRID))
        assert format_bound >= magnitude_bound >= max(-low, high)
        assert required <= sufficient <= min(common_width, format_width)
        if raw is not None:
            plane, group = raw_phase_limits(*raw, time, n)
            independent_group_order = [value for tap in chunks(groups, 3)
                                       for segment in zip(*tap, strict=True) for value in segment]
            assert checked_prefixes(terms, plane) == total
            assert checked_prefixes(independent_group_order, group) == total
            widest_raw_plane = max(widest_raw_plane, signed_width(max(plane) >> (header - GRID)))
            widest_raw_group = max(widest_raw_group, signed_width(max(group) >> (header - GRID)))
        rounded = round32(total)
        modes = dict(exact=total, rounded=rounded, serial=serial32(terms),
                     grouped=serial32(tuple(serial32(group) for group in groups)),
                     balanced=balanced32(terms))
        counts["output_lanes"] += 1
        counts[f"actual_bits_{required}"] += 1
        counts[f"bound_bits_{sufficient}"] += 1
        counts[f"panel_grid_bits_{common_width}"] += 1
        for key, value in modes.items():
            packets[key].append(value)
            if key not in ("exact", "rounded"):
                counts[key + "_disagreements"] += value != rounded
                if not rounded:
                    ulp_shift = 0
                else:
                    ulp_shift = max(0, abs(rounded).bit_length() - 24)
                error = abs(value - rounded)
                ulp_ceiling = (error + (1 << ulp_shift) - 1) >> ulp_shift
                previous = counts[key + "_max_rounded_target_ulp_ceiling"]
                counts[key + "_max_rounded_target_ulp_ceiling"] = max(previous, ulp_ceiling)
        widest_actual = max(widest_actual, required)
        widest_bound = max(widest_bound, sufficient)
        widest_common = max(widest_common, common_width)
        widest_format = max(widest_format, format_width)

    counts["panels"] += 1
    widths = dict(observed=widest_actual, bound=widest_bound, common_grid=widest_common, format_bound=widest_format)
    if raw is not None:
        widths.update(raw_plane=widest_raw_plane, raw_group=widest_raw_group)
    for mode, width in widths.items():
        counts[f"panel_{mode}_bits_{width}"] += 1
        counts[f"panel_{mode}_fits_24"] += width <= 24
        counts[f"panel_{mode}_fits_32"] += width <= 32
    return packets


def flatten_outputs(stream, counts, raw=None):
    result = defaultdict(list)
    for (time, temporal), begin in product(enumerate(stream), range(0, CHANNELS, PANEL)):
        for mode, view in measured_panel(temporal, begin, counts, time, raw).items():
            result[mode].extend(view)
    return result


def controls():
    # Each partial is exactly representable, but early rounding loses one
    # in a cancellation. A fixed narrow interval can overflow in one order.
    first = scaled(1 << 24, 0)
    one = scaled(1, 0)
    assert serial32((first, one, -first)) == 0
    assert serial32((first, -first, one)) == one
    assert round32(sum((first, one, -first))) == one
    assert balanced32((first, one, -first)) == 0
    assert round32(-first - one) == -first
    assert round32(first + 3 * one) == first + 4 * one
    assert interval_width(-128, 127) == 8 and interval_width(-128, 128) == 9
    for bound in range(1, 20):
        assert signed_width(bound) == min(width for width in range(1, 8) if bound < 1 << (width - 1))
    return 27


def audit(spec):
    by_layer = defaultdict(list)
    layers = {}
    for layer, call in spec["pairs"]:
        data = load(spec, f"{spec['capture']}/samples/call-{call:04d}.npz")
        by_layer[layer].extend(source_tiles(data))
    for layer, tiles in sorted(by_layer.items()):
        weights, w_exponents = load_weights(load(spec, f"{spec['weights']}/layer{layer:03d}-weights.npz"))
        winograd, rounded, headers = prepared_weights(weights)
        banks = (tuple(tuple(rhs_cache(block) for block in tap) for tap in weights),
                 tuple(tuple(rhs_cache(block) for block in tap) for tap in rounded))
        phase_descriptors = raw_phase_descriptors(rounded, headers)
        descriptor_count = sum(len(group) for tap in phase_descriptors for time in tap for lane in time
                               for prefix in lane for group in prefix)
        counts = {name: Counter() for name in ("im2col", "winograd")}
        errors = {name: defaultdict(Counter) for name in counts}
        for tile in tiles:
            codes, decoded, exponents = quantized(tile)
            exact_direct, exact_winograd, unit = outputs(*prepared_sources(decoded), weights, winograd, rounded,
                                                        headers, w_exponents)
            references = dict(im2col=exact_direct, winograd=exact_winograd)
            streams = build_streams(codes, exponents, banks, w_exponents, headers, counts)
            for route, stream in streams.items():
                raw = (phase_descriptors, raw_peaks(codes), exponents, w_exponents) if route == "winograd" else None
                result = flatten_outputs(stream, counts[route], raw)
                assert result["exact"] == [scaled(value, unit) for value in references[route]]
                for mode in ("rounded", "serial", "grouped", "balanced"):
                    errors[route][mode].update(powers(result["exact"], result[mode], GRID))
        layers[layer] = dict(tiles=len(tiles), counts=counts, errors=errors, raw_descriptor_count=descriptor_count)
    assert sum(value["tiles"] for value in layers.values()) == 24
    return layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    layers = audit(json.loads(PROTOCOL.read_bytes()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(controls=checked, layers=layers), indent=2) + "\n")
    print(f"Verified {checked} controls and 24 learned Wan tiles through two physical-width panels.")


if __name__ == "__main__":
    main()
