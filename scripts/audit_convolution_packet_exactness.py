"""Compare lossless prepared INT4 packets on matched archived spatial tiles."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from typing import NamedTuple

from bf16_common_lattice import grouped, minimum_header
from conv_budgeted_issues import G2, LANES, PROTOCOL, matrix_transform, term_axes, weights
from conv_lattice_promotion import UNIT, raw_integer, source_arrays, supports
from lowbit_convolution_vector_contract import BT


DENSE = tuple(range(9))
TWO_TAPS = (3, 4)
SITES = tuple(product(range(2), repeat=2))
DIRECT, PLANES = supports()
OUTPUTS = 4


class Packet(NamedTuple):
    source: tuple
    weight: tuple
    output: tuple


def destinations(*sites):
    return tuple(int(site in sites) for site in range(len(SITES)))


def layout(taps, route):
    if route == "im2col":
        return [Packet(DIRECT[site * 9 + tap], ((tap, 4),), destinations(site))
                for site, tap in product(range(len(SITES)), taps)]
    if route == "winograd":
        packets = []
        for plane, (ty, tx) in enumerate(product(range(4), repeat=2)):
            form = tuple((tap, G2[ty][tap // 3] * G2[tx][tap % 3]) for tap in taps
                         if G2[ty][tap // 3] and G2[tx][tap % 3])
            if form:
                packets.append(Packet(PLANES[plane], form, tuple(term_axes(ty, tx))))
        return packets
    assert route == "pair" and taps == TWO_TAPS
    left, right = taps
    packets = []
    for row in range(2):
        first = 4 * (row + 1)
        middle, last = first + 1, first + 2
        output = 2 * row
        packets.extend((
            Packet(((first, 1), (middle, -1)), ((left, 4),), destinations(output)),
            Packet(((middle, 1),), ((left, 4), (right, 4)), destinations(output, output + 1)),
            Packet(((last, 1), (middle, -1)), ((right, 4),), destinations(output + 1)),
        ))
    return packets


def linear(values, form):
    return sum(coefficient * values[index] for index, coefficient in form)


def nearest_even(value, step):
    quotient, residue = divmod(abs(value), step)
    upward = 2 * residue > step or (2 * residue == step and quotient % 2)
    return (quotient + int(upward)) * (-1 if value < 0 else 1)


def source_codes(raw):
    peak = max(abs(value) for channel in raw for value in channel)
    exponent = max(UNIT, minimum_header(peak, UNIT, 7)) if peak else UNIT
    step = 1 << (exponent - UNIT)
    narrow = [tuple(nearest_even(value, step) for value in channel) for channel in raw]
    assert all(abs(value) <= 7 for channel in narrow for value in channel)
    return narrow, step


def code_shift(peak):
    return int(peak > 7) + int(peak > 14)


def spatial_extrema(codes):
    columns = tuple(zip(*codes, strict=True))
    return tuple((min(column), max(column)) for column in columns)


def packet_formats(codes, form, extrema):
    values = [linear(channel, form) for channel in codes]
    peak = max(map(abs, values))
    upper = sum(max(map(abs, extrema[index])) for index, _ in form)
    lower_end = sum(coefficient * extrema[index][int(coefficient < 0)] for index, coefficient in form)
    upper_end = sum(coefficient * extrema[index][int(coefficient > 0)] for index, coefficient in form)
    interval = max(abs(lower_end), abs(upper_end))
    assert peak <= interval <= upper <= 28
    residue_or = 0
    for channel, value in zip(codes, values, strict=True):
        parts = [channel[index] for index, _ in form]
        raw_parity = sum(part & 1 for part in parts) & 1
        raw_residue = sum(coefficient * (channel[index] & 3)
                          for index, coefficient in form) & 3
        assert raw_residue == (value & 3) and raw_parity == (raw_residue & 1)
        residue_or |= raw_residue

    shift = code_shift(peak)
    digest = (1 << shift) - 1
    exact = (residue_or & digest) == 0
    offered = code_shift(upper)
    conservative = (residue_or & ((1 << offered) - 1)) == 0
    interval_shift = code_shift(interval)
    signed_certificate = (residue_or & ((1 << interval_shift) - 1)) == 0
    brute = any(all(value % step == 0 and abs(value) <= 7 * step for value in values)
                for step in (1, 2, 4))
    assert exact == brute and conservative <= signed_certificate <= exact
    step = 1 << shift
    rounded = [nearest_even(value, step) * step for value in values]
    assert (rounded == values) == exact
    return values, rounded, shift, offered, exact, conservative, signed_certificate


def add_projection(outputs, value, target, panel):
    for i, coefficient in enumerate(target):
        outputs[panel * len(SITES) + i] += coefficient * value


def lower(raw, codes, kernels, packets):
    count = Counter()
    outputs = {key: [0] * (OUTPUTS * len(SITES)) for key in ("raw", "exact", "forced4")}
    forms = defaultdict(set)
    extrema = spatial_extrema(codes)
    for packet in packets:
        exact, rounded, shift, offered, fits, certified, signed = packet_formats(codes, packet.source, extrema)
        support = tuple(index for index, _ in packet.source)
        forms["all"].add(support)
        if shift == 1:
            forms["parity_when_needed"].add(support)
        if shift == 2:
            forms["two_bits_when_needed"].add(packet.source)
        count["packets"] += 1
        count["unit_exact"] += shift == 0
        count["even_exact"] += fits and shift == 1
        count["multiple_of_four_exact"] += fits and shift == 2
        count["exact"] += fits
        count["conservative_exact"] += certified
        count["signed_interval_exact"] += signed
        count[f"cover_shift_{shift}"] += 1
        count[f"bound_shift_{offered}"] += 1
        count["mixed_payload"] += LANES // 2 if fits else LANES
        count["conservative_payload"] += LANES // 2 if certified else LANES
        count["signed_interval_payload"] += LANES // 2 if signed else LANES

        wide = [linear(channel, packet.source) for channel in raw]
        for panel in range(OUTPUTS):
            start = LANES * panel
            prepared = [linear(kernel, packet.weight) for kernel in kernels[start:start + LANES]]
            for name, sequence in (("raw", wide), ("exact", exact), ("forced4", rounded)):
                dot = sum(x * w for x, w in zip(sequence, prepared, strict=True))
                add_projection(outputs[name], dot, packet.output, panel)

    for name in forms:
        count[name + "_source_forms"] = len(forms[name])
    count["all_packets_fit"] = count["packets"] == count["exact"]
    count["all_packets_certified"] = count["packets"] == count["conservative_exact"]
    count["all_packets_signed_certified"] = count["packets"] == count["signed_interval_exact"]
    return dict(count), outputs


def receiving(values):
    relu = [max(0, v) for v in values]
    contrast = [relu[i + 1] - relu[i] for i in range(0, len(relu), 2)]
    return dict(spatial=values, relu=relu, relu_contrast=contrast)


def error_ledger(reference, candidate):
    expected, actual = receiving(reference), receiving(candidate)
    return {key: [sum(v**2 for v in values),
                  sum((a - b)**2 for a, b in zip(values, actual[key], strict=True))]
            for key, values in expected.items()}


def controls():
    support = ((0, 1), (1, -1), (2, 1), (3, 1))
    outcomes = set()
    for values in product(range(-7, 8), repeat=4):
        codes = (values,)
        result, _, shift, _, exact, _, _ = packet_formats(codes, support, spatial_extrema(codes))
        assert abs(result[0]) <= 28
        outcomes.add((shift, exact))
    assert outcomes == {(0, True), (1, True), (1, False), (2, True), (2, False)}
    for follower, expected in ((1, False), (2, False), (4, True)):
        codes = ((5, -5, 5, 5), (0, 0, 0, follower))
        _, _, shift, _, exact, _, _ = packet_formats(codes, support, spatial_extrema(codes))
        assert shift == 2 and exact == expected
    return 15**4


def verify_residue_basis():
    # S*BT = diag(1,1,1,2)*F; both S and F are integer-invertible.
    change_output = ((1, 0, 0, 0), (0, 1, 0, 0), (0, -1, 0, 1), (0, 1, 1, 0))
    change_source = ((1, 0, -1, 0), (0, 1, 1, 0), (0, 0, -1, -1), (0, 0, 1, 0))
    inverse_source = ((1, 0, 0, 1), (0, 1, 0, -1), (0, 0, 0, 1), (0, 0, -1, -1))
    factors = (1, 1, 1, 2)
    reachable_parities = {0}
    for row, column in product(range(4), repeat=2):
        impulse = [[int((i, j) == (row, column)) for j in range(4)] for i in range(4)]
        transformed = matrix_transform(BT, impulse)
        basis = matrix_transform(change_source, impulse)
        observed = matrix_transform(change_output, transformed)
        assert observed == [[factors[i] * factors[j] * basis[i][j] for j in range(4)] for i in range(4)]
        assert matrix_transform(change_output, observed) == transformed
        assert matrix_transform(inverse_source, basis) == impulse
        parity = sum((transformed[i][j] & 1) << (4 * i + j) for i, j in product(range(4), repeat=2))
        reachable_parities |= {state ^ parity for state in reachable_parities}

    multiplicities = Counter(a * b for a, b in product(factors, repeat=2))
    image_bits = {str(width): sum(count * max(0, width - factor.bit_length() + 1)
                                 for factor, count in multiplicities.items()) for width in (1, 2, 3)}
    assert len(reachable_parities) == 1 << image_bits["1"]
    assert image_bits == {"1": 9, "2": 24, "3": 40}
    return dict(basis_impulses=16, diagonal_multiplicities=multiplicities, image_bits=image_bits)


def replay(spec):
    kernels = weights(LANES, OUTPUTS, "signed")
    for archive in spec["archives"]:
        for key, pairs in grouped(archive, spec):
            assert all(not word & 65535 for pair in pairs for word in pair)
            raw = [tuple(raw_integer(word) for word in tile)
                   for tile in source_arrays([(a >> 16, b >> 16) for a, b in pairs])]
            assert len(raw) == LANES
            codes, step = source_codes(raw)
            records = {}
            for mask, taps, paths in (("dense", DENSE, ("im2col", "winograd")),
                                       ("two_taps", TWO_TAPS, ("im2col", "winograd", "pair"))):
                counts, direct = lower(raw, codes, kernels, layout(taps, paths[0]))
                assert counts["packets"] == counts["exact"]
                for route in paths:
                    counts, candidate = lower(raw, codes, kernels, layout(taps, route))
                    assert direct["raw"] == candidate["raw"] and direct["exact"] == candidate["exact"]
                    exact = [step * value for value in candidate["exact"]]
                    forced = [step * value for value in candidate["forced4"]]
                    records[f"{mask}/{route}"] = dict(
                        counts=counts,
                        shared_source_error=error_ledger(candidate["raw"], exact),
                        transform_only_error=error_ledger(exact, forced),
                        total_forced_error=error_ledger(candidate["raw"], forced),
                    )
            yield dict(key=key, scale=step.bit_length() - 1 + UNIT, routes=records)


def aggregate(rows):
    totals = defaultdict(Counter)
    powers = defaultdict(Counter)
    for row in rows:
        families = ("all", row["key"][0].split("/", 1)[0].split("-", 1)[0])
        for family, (route, item) in product(families, row["routes"].items()):
            label = f"{family}/{route}"
            totals[label].update(item["counts"])
            totals[label]["tiles"] += 1
            for error in ("shared_source_error", "transform_only_error", "total_forced_error"):
                for receiver, (power, squared) in item[error].items():
                    powers[label][f"{error}/{receiver}/reference"] += power
                    powers[label][f"{error}/{receiver}/squared"] += squared
    return dict(counts=totals, squared_errors=powers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    residue_basis = verify_residue_basis()
    rows = list(replay(json.loads(PROTOCOL.read_bytes())))
    assert len(rows) == 32
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(controls=checked, residue_basis=residue_basis, rows=rows, summary=aggregate(rows))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {checked} small integer supports and {len(rows)} matched archived tiles.")


if __name__ == "__main__":
    main()
