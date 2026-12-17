"""Compare pre-transform sign observations with exact packet covering scales."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from bf16_common_lattice import grouped, minimum_header
from conv_budgeted_issues import LANES, UNIT as ISSUE_UNIT, blocks, matrix_transform, round_group, weights
from conv_lattice_promotion import UNIT as SOURCE_UNIT, raw_integer, source_arrays, supports
from lowbit_convolution_vector_contract import BT


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-budgeted-issues-20261216/protocol.json"
OPERAND_SHIFT = SOURCE_UNIT - ISSUE_UNIT
MULTIPLICITY = (1, 2, 2, 1)
PARTITIONS = {
    "magnitudes": tuple(range(16)),
    "rows": tuple(y for y, _ in product(range(4), repeat=2)),
    "columns": tuple(x for _, x in product(range(4), repeat=2)),
    "parity_blocks": tuple(2 * (y % 2) + x % 2 for y, x in product(range(4), repeat=2)),
    "exact": (0,) * 16,
}


def transform(source):
    tile = [source[i:i + 4] for i in range(0, 16, 4)]
    return [v for row in matrix_transform(BT, tile) for v in row]


def radii(source, coordinate_supports, partition):
    """Independent global sign per observed component."""
    result = []
    for terms in coordinate_supports:
        contribution = {}
        for index, coefficient in terms:
            component = partition[index]
            contribution[component] = contribution.get(component, 0) + coefficient * source[index]
        result.append(sum(map(abs, contribution.values())))
    return result


def observed_bits(source, partition):
    active = [part for value, part in zip(source, partition, strict=True) if value]
    return len(active) - len(set(active))


def direct_energy(source):
    return sum(value**2 * MULTIPLICITY[y] * MULTIPLICITY[x]
               for value, (y, x) in zip(source, product(range(4), repeat=2), strict=True))


def packet_bounds(channels, coordinate_supports):
    peaks = {name: [0] * 16 for name in PARTITIONS}
    bit_cost = dict.fromkeys(PARTITIONS, 0)
    for source in channels:
        transformed = transform(source)
        first, second = direct_energy(source), sum(v**2 for v in transformed)
        assert first <= 4 * second and second <= 4 * first
        for name, partition in PARTITIONS.items():
            limits = radii(source, coordinate_supports, partition)
            assert all(abs(v) <= u for v, u in zip(transformed, limits, strict=True))
            if name == "exact":
                assert limits == list(map(abs, transformed))
            peaks[name] = [max(a, b) for a, b in zip(peaks[name], limits, strict=True)]
            bit_cost[name] += observed_bits(source, partition)
    return peaks, bit_cost


def peak_header(value, bits):
    return minimum_header(value, SOURCE_UNIT, (1 << (bits - 1)) - 1) if value else ISSUE_UNIT


def add_projection(result, row, kernels, mask):
    for output, weights_row in enumerate(kernels):
        dot = sum(x * w for x, w in zip(row, weights_row, strict=True))
        for i, coefficient in enumerate(mask):
            result[4 * output + i] += coefficient * dot


def measure(bits, source_peak, peaks, im2col, winograd):
    # Each record is one input tile and channel group, with four synthetic
    # filter outputs. Both formulations must reconstruct the same reference.
    reference = [0] * 16
    direct_error = [0] * 16
    for row, kernels, mask in im2col:
        add_projection(reference, row, kernels, mask)
        _, error = round_group(row, bits)
        add_projection(direct_error, error, kernels, mask)
    reconstructed = [0] * 16
    peak_oracle = [max(map(abs, row)) for row, _, _ in winograd]
    assert peak_oracle == [v << OPERAND_SHIFT for v in peaks["exact"]]
    offered = peak_header(source_peak, bits)
    assert all(max(map(abs, row)) <= source_peak << OPERAND_SHIFT for row, _, _ in im2col)
    cap = (1 << (bits - 1)) - 1
    plans = {}
    for i, (row, kernels, mask) in enumerate(winograd):
        add_projection(reconstructed, row, kernels, mask)
        for name, radii_for_tile in peaks.items():
            radius = radii_for_tile[i]
            assert radius << OPERAND_SHIFT >= peak_oracle[i]
            header, errors = round_group([*row, radius << OPERAND_SHIFT], bits)
            assert not radius or header == peak_header(radius, bits)
            plan = plans.setdefault(name, {"headers": [], "error": [0] * 16})
            plan["headers"].append(peak_header(radius, bits))
            add_projection(plan["error"], errors[:-1], kernels, mask)
    assert reference == reconstructed
    for name, plan in plans.items():
        plan["radius"] = peaks[name]
        plan["within_common_scale"] = [
            sum(u << OPERAND_SHIFT <= cap << (offered - ISSUE_UNIT + extra) for u in peaks[name])
            for extra in range(3)
        ]
    return dict(bits=bits, common_header=offered, reference=reference, im2col_error=direct_error, plans=plans)


def controls(coordinate_supports):
    tile_sets = (
        ((0, 2, 8, 10), (1, 2, 1, 3)),
        ((0, 5, 6, 8, 10, 15), (3, 5, 2, 7, 4, 1)),
        ((1, 2, 4, 6, 9, 10), (4, 1, 6, 3, 2, 4)),
        ((0, 10), (1, 1)),
    )
    tested = 0
    for positions, magnitudes in tile_sets:
        for signs in product((-1, 1), repeat=len(positions)):
            source = [0] * 16
            for i, v, s in zip(positions, magnitudes, signs, strict=True):
                source[i] = v * s
            for partition in PARTITIONS.values():
                components = sorted({partition[i] for i in positions})
                values = []
                for reversals in product((-1, 1), repeat=len(components)):
                    sign = dict(zip(components, reversals, strict=True))
                    values.append(transform([v * sign.get(c, 1) for v, c in zip(source, partition, strict=True)]))
                peaks = [max(map(abs, column)) for column in zip(*values, strict=True)]
                assert peaks == radii(source, coordinate_supports, partition)
                tested += 1
    for source, direct, winograd, peak in (
        ((2, 0, 1, 0), 36, 9, 1),
        ((1, 0, -1, 0), 9, 36, 4),
        ((1, 0, 1, 0), 9, 4, 1),
    ):
        tile = [a * b for a, b in product(source, repeat=2)]
        transformed = transform(tile)
        assert direct_energy(tile) == direct and sum(v**2 for v in transformed) == winograd
        assert max(map(abs, transformed)) == peak
    return tested


def run(spec, coordinate_supports):
    for archive in spec["archives"]:
        for key, raw in grouped(archive, spec):
            pairs = [(a >> 16, b >> 16) for a, b in raw]
            pixels = [[raw_integer(word) for word in tile] for tile in source_arrays(pairs)]
            assert len(pixels) == LANES
            peaks, bit_cost = packet_bounds(pixels, coordinate_supports)
            source_peak = max(abs(v) for tile in pixels for v in tile)
            filters = weights(LANES, 4, "signed")
            direct, winograd = (list(blocks(pairs, filters, 4, path)) for path in ("im2col", "winograd"))
            assert len(direct) == 36 and len(winograd) == 16
            records = [measure(bits, source_peak, peaks, direct, winograd) for bits in spec["widths"]]
            yield dict(key=key, bit_cost=bit_cost, source_peak=source_peak, cases=records,
                       truncated_inputs=sum(bool(v & 65535) for pair in raw for v in pair))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw_protocol = PROTOCOL.read_bytes()
    protocol = json.loads(raw_protocol)
    _, coordinate_supports = supports()
    tested = controls(coordinate_supports)
    rows = list(run(protocol, coordinate_supports))
    args.output.mkdir(parents=True, exist_ok=True)
    record = dict(protocol_sha256=sha256(raw_protocol).hexdigest(), checked_sign_cases=tested, rows=rows)
    (args.output / "sign-ranges.json.gz").write_bytes(
        gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0))
    print(tested, len(rows), flush=True)


if __name__ == "__main__":
    main()
