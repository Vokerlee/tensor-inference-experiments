"""Compare pre-transform sign observations with exact packet covering scales."""

import argparse
import gzip
from hashlib import sha256
from itertools import combinations, product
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
MODES = (*PARTITIONS, "one_pair")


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


def choose_pair(source, coordinate_supports, upper, threshold):
    """Spend one sign bit only where cancellation could resolve a range excess."""
    choices = {}
    for radius, terms in zip(upper, coordinate_supports, strict=True):
        excess = radius - threshold
        if excess <= 0:
            continue
        for (i, a), (j, b) in combinations(terms, 2):
            decrease = 2 * min(abs(a * source[i]), abs(b * source[j]))
            if decrease >= excess:
                key = min(i, j), max(i, j)
                count, slack = choices.get(key, (0, 0))
                choices[key] = count + 1, slack + decrease - excess
    return max(choices, key=choices.get) if choices else None


def packet_bounds(channels, coordinate_supports, threshold):
    peaks = {name: [0] * 16 for name in MODES}
    bit_cost = dict.fromkeys(MODES, 0)
    for source in channels:
        transformed = transform(source)
        first, second = direct_energy(source), sum(v**2 for v in transformed)
        assert first <= 4 * second and second <= 4 * first
        limits_by_mode = {name: radii(source, coordinate_supports, partition)
                          for name, partition in PARTITIONS.items()}
        pair = choose_pair(source, coordinate_supports, limits_by_mode["magnitudes"], threshold)
        template = list(PARTITIONS["magnitudes"])
        if pair is not None:
            a, b = pair
            template[b] = a
        limits_by_mode["one_pair"] = radii(source, coordinate_supports, template)
        for name, limits in limits_by_mode.items():
            assert all(abs(v) <= u for v, u in zip(transformed, limits, strict=True))
            if name == "exact":
                assert limits == list(map(abs, transformed))
            peaks[name] = [max(a, b) for a, b in zip(peaks[name], limits, strict=True)]
            bit_cost[name] += observed_bits(source, template if name == "one_pair" else PARTITIONS[name])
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
            source_peak = max(abs(v) for tile in pixels for v in tile)
            offer = peak_header(source_peak, 8)
            # The offer is on the issue lattice. Round down when projecting
            # its threshold to the raw-source lattice used by the observer.
            threshold = (127 << (offer - ISSUE_UNIT)) >> OPERAND_SHIFT
            peaks, bit_cost = packet_bounds(pixels, coordinate_supports, threshold)
            filters = weights(LANES, 4, "signed")
            direct, winograd = (list(blocks(pairs, filters, 4, path)) for path in ("im2col", "winograd"))
            assert len(direct) == 36 and len(winograd) == 16
            records = [measure(bits, source_peak, peaks, direct, winograd) for bits in spec["widths"]]
            yield dict(key=key, bit_cost=bit_cost, source_peak=source_peak, cases=records,
                       truncated_inputs=sum(bool(v & 65535) for pair in raw for v in pair))


def spatial_energies(reference, error):
    output = [a + e for a, e in zip(reference, error, strict=True)]
    before = [max(0, v) for v in reference]
    after = [max(0, v) for v in output]
    contrast = lambda values: [values[i + 1] - values[i] for i in range(0, len(values), 2)]
    cases = (
        (reference, output),
        (before, after),
        (contrast(before), contrast(after)),
    )
    return [[sum(v**2 for v in wide), sum((v - w)**2 for v, w in zip(wide, narrow, strict=True))]
            for wide, narrow in cases]


def summarize(rows):
    sample = {}
    for bits in (4, 8):
        result = {mode: {"packets_within": [0] * 3, "tiles_within": [0] * 3,
                         "equal_headers": 0, "extra_bits": 0, "energies": [[0, 0] for _ in range(3)]}
                  for mode in (*MODES, "im2col")}
        for row in rows:
            case, = (c for c in row["cases"] if c["bits"] == bits)
            reference = case["reference"]
            for mode, record in result.items():
                if mode == "im2col":
                    error = case["im2col_error"]
                else:
                    plan = case["plans"][mode]
                    error = plan["error"]
                    packets = plan["within_common_scale"]
                    record["equal_headers"] += sum(a == b for a, b in zip(
                        plan["headers"], case["plans"]["exact"]["headers"], strict=True))
                    record["extra_bits"] += row["bit_cost"][mode]
                    for j, count in enumerate(packets):
                        record["packets_within"][j] += count
                        record["tiles_within"][j] += count == 16
                for energy, contribution in zip(record["energies"], spatial_energies(reference, error), strict=True):
                    energy[0] += contribution[0]
                    energy[1] += contribution[1]
        sample[str(bits)] = result
    return sample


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
    families = {label: [r for r in rows if r["key"][0].startswith(label)] for label in ("LTX", "SANA")}
    record = dict(protocol_sha256=sha256(raw_protocol).hexdigest(), checked_sign_cases=tested, rows=rows,
                  summary=summarize(rows), families={name: summarize(group) for name, group in families.items()},
                  truncated_inputs=sum(row["truncated_inputs"] for row in rows))
    (args.output / "sign-ranges.json.gz").write_bytes(
        gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0))
    print(tested, len(rows), flush=True)


if __name__ == "__main__":
    main()
