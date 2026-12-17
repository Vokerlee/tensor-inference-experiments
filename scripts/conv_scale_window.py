"""Compare scale windows and inverse placement on matched finite convolutions."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from bf16_common_lattice import grouped
from conv_budgeted_issues import AT, LANES, UNIT, blocks, weights
from conv_lattice_promotion import raw_integer, source_arrays, supports
from conv_relative_sign_ranges import (
    OPERAND_SHIFT, PARTITIONS, PROTOCOL, add_projection, peak_header, radii, spatial_energies,
)
from shared_shift_precision_gate import fp32, round_div


PRODUCT_UNIT = UNIT - 2
HEADER_BITS = 9
TAG_BITS = 2
VECTOR_BYTES = 128 * 4


def encoded_window(headers):
    """Keep the most headers in a three-value window, with explicit escapes."""
    base = min(set(headers), key=lambda h: (-sum(h <= e <= h + 2 for e in headers), h))
    codes = [e - base if base <= e <= base + 2 else 3 for e in headers]
    escaped = [e for code, e in zip(codes, headers, strict=True) if code == 3]
    stream = iter(escaped)
    assert [next(stream) if code == 3 else base + code for code in codes] == headers
    assert next(stream, None) is None
    bits = HEADER_BITS + TAG_BITS * len(codes) + HEADER_BITS * len(escaped)
    return base, len(escaped), (bits + 7) // 8


def scale_menu(headers, source):
    maximum = max(headers)
    assert maximum <= source + 2
    return {
        "independent": headers,
        "shared": [maximum] * len(headers),
        "source_floor": [max(source, e) for e in headers],
        "window_1": [max(maximum - 1, e) for e in headers],
        "tight_window": [max(maximum - 2, e) for e in headers],
        "window_3": [max(maximum - 3, e) for e in headers],
    }


def signed_width(magnitude):
    return 1 + magnitude.bit_length()


def sum_widths(planes, exponents, coefficients, floor):
    center = bound = maximum = capacity_bound = 0
    for (dot, l1, capacity_l1), exponent, weight in zip(planes, exponents, coefficients, strict=True):
        if weight and capacity_l1:
            factor = 1 << (exponent - floor)
            center += factor * weight * dot
            bound += factor * abs(weight) * l1
            capacity_bound += factor * abs(weight) * capacity_l1
            maximum = max(maximum, abs(center))
    return signed_width(maximum), signed_width(bound), signed_width(capacity_bound)


def inverse_widths(products, headers):
    row_fans = [[int(i // 4 == y) * v[i % 4] for i in range(16)]
                for y, v in product(range(4), AT)]
    output_fans = [[v[i // 4] * h[i % 4] for i in range(16)] for v, h in product(AT, repeat=2)]
    result = {"tile_floor": [0, 0, 0], "fan_floor": [0, 0, 0]}
    for output_terms in zip(*products, strict=True):
        tile_floor = min((headers[j] for j, (_, _, bound) in enumerate(output_terms) if bound), default=0)
        for fan in (*row_fans, *output_fans):
            fan_floor = min((headers[j] for j, w in enumerate(fan) if w and output_terms[j][2]), default=0)
            for name, floor in (("tile_floor", tile_floor), ("fan_floor", fan_floor)):
                result[name] = [max(a, b) for a, b in zip(
                    result[name], sum_widths(output_terms, headers, fan, floor), strict=True)]
    return result


def fp32_sum(values):
    total = 0
    for item in values:
        total = fp32(total + item, PRODUCT_UNIT)
    return total


def outside_inverse(values):
    grid = [values[p:p + 4] for p in range(0, 16, 4)]
    stage = [[fp32_sum(x * w for x, w in zip(row, axis, strict=True)) for axis in AT]
             for row in grid]
    return [fp32_sum(x * w for x, w in zip(col, axis, strict=True))
            for axis, col in product(AT, list(zip(*stage, strict=True)))]


def project(packets, headers, bits, path, weight_exponents=None):
    products = []
    limit = (1 << (bits - 1)) - 1
    for (values, kernels, _), exponent in zip(packets, headers, strict=True):
        step = 1 << (exponent - UNIT)
        coded = [round_div(v, step) for v in values]
        maximum = max(map(abs, coded))
        assert maximum <= limit
        output = []
        for row in kernels:
            assert max(map(abs, row)) <= 127
            sum_abs = sum(map(abs, row))
            output.append((sum(q * w for q, w in zip(coded, row, strict=True)), maximum * sum_abs, limit * sum_abs))
        products.append(output)
    physical = headers if weight_exponents is None else [a + w for a, w in zip(headers, weight_exponents, strict=True)]
    exact, external, impacts = [], [], []
    for terms in zip(*products, strict=True):
        scaled = [p << (exponent - UNIT) for (p, _, _), exponent in zip(terms, physical, strict=True)]
        returned = [fp32(p, PRODUCT_UNIT) for p in scaled]
        if path == "winograd":
            output = [sum(v[i // 4] * h[i % 4] * x for i, x in enumerate(scaled))
                      for v, h in product(AT, repeat=2)]
            decoded = outside_inverse(returned)
        else:
            output = [sum(scaled[i:i + 9]) for i in range(0, 36, 9)]
            decoded = [fp32_sum(returned[i:i + 9]) for i in range(0, 36, 9)]
        exact.extend(output)
        external.extend(decoded)
        impacts.extend(fp32(r, PRODUCT_UNIT) for r in output)
    rounding = dict(local_changed=sum(a != b for a, b in zip(exact, impacts, strict=True)),
                    remote_changed=sum(a != b for a, b in zip(exact, external, strict=True)),
                    placement_changed=sum(a != b for a, b in zip(impacts, external, strict=True)),
                    placement_peak=max(abs(a - b) for a, b in zip(impacts, external, strict=True)))
    return dict(local=impacts, remote=external, exact=exact, rounding=rounding,
                widths=inverse_widths(products, physical) if path == "winograd" else None)


def measure(protocol, coordinate_supports):
    for archive in protocol["archives"]:
        for key, raw in grouped(archive, protocol):
            assert all(v & 65535 == 0 for pair in raw for v in pair)
            pairs = [(a >> 16, b >> 16) for a, b in raw]
            source = [[raw_integer(word) for word in tile] for tile in source_arrays(pairs)]
            assert len(source) == LANES
            pixel_peak = max(abs(v) for tile in source for v in tile)
            limits = [0] * 16
            for tile in source:
                ideal = radii(tile, coordinate_supports, PARTITIONS["magnitudes"])
                limits = [max(x, y) for x, y in zip(limits, ideal, strict=True)]
            filters = weights(LANES, 4, "signed")
            paths = {path: list(blocks(pairs, filters, 4, path)) for path in ("im2col", "winograd")}
            references = {}
            for path, packets in paths.items():
                reference = [0] * 16
                for packet in packets:
                    add_projection(reference, *packet)
                references[path] = reference
            assert references["im2col"] == references["winograd"]
            reference = references["im2col"]
            outcomes = []
            for bits in protocol["widths"]:
                base = peak_header(pixel_peak, bits)
                for path, packets in paths.items():
                    exact_peaks = [max(map(abs, values)) for values, _, _ in packets]
                    assert all(p % (1 << OPERAND_SHIFT) == 0 for p in exact_peaks)
                    observers = {"exact": [p >> OPERAND_SHIFT for p in exact_peaks]}
                    if path == "winograd":
                        observers["magnitudes"] = limits
                    for observation, peaks in observers.items():
                        headers = [peak_header(p, bits) if p else base for p in peaks]
                        menu = scale_menu(headers, base) if path == "winograd" else {"independent": headers}
                        for mode, exponents in menu.items():
                            result = project(packets, exponents, bits, path)
                            _, escapes, compressed = encoded_window(exponents)
                            packed = (HEADER_BITS * len(exponents) + 7) // 8
                            metadata = {"independent": min(packed, compressed),
                                        "shared": (HEADER_BITS + 7) // 8,
                                        "source_floor": (HEADER_BITS + TAG_BITS * len(exponents) + 7) // 8,
                                        "window_1": (HEADER_BITS + len(exponents) + 7) // 8,
                                        "tight_window": (HEADER_BITS + TAG_BITS * len(exponents) + 7) // 8,
                                        "window_3": (HEADER_BITS + TAG_BITS * len(exponents) + 7) // 8}
                            payload_bits = min(HEADER_BITS * len(exponents),
                                               HEADER_BITS * (1 + escapes) + TAG_BITS * len(exponents))
                            inband = (1 + payload_bits + 7) // 8 if mode == "independent" else metadata[mode]
                            for label in ("local", "remote", "exact"):
                                errors = [got - ref for ref, got in zip(reference, result[label], strict=True)]
                                result[label] = spatial_energies(reference, errors)
                            outcomes.append(dict(bits=bits, path=path, observation=observation, mode=mode,
                                                 headers=exponents, metadata=metadata[mode], packed=packed,
                                                 metadata_with_selector=inband,
                                                 escapes=escapes, return_bytes=[4 * VECTOR_BYTES, len(packets) * VECTOR_BYTES],
                                                 **result))
            yield dict(key=key, outcomes=outcomes)


def controls():
    checks = 0
    for values in product(range(-2, 3), repeat=4):
        terms = [(v, abs(v), 2) for v in values]
        for shifts in ((0, 0, 0, 0), (0, 1, 2, 2), (0, 3, 7, 0)):
            x, y, z = sum_widths(terms, shifts, (1, -1, 1, -1), 0)
            aligned = sum((weight * p) << e for weight, p, e in zip((1, -1, 1, -1), values, shifts, strict=True))
            assert signed_width(abs(aligned)) <= x <= y <= z
            base, escapes, size = encoded_window(list(shifts))
            assert escapes == sum(not base <= e <= base + 2 for e in shifts)
            assert size * 8 >= HEADER_BITS + TAG_BITS * len(shifts) + HEADER_BITS * escapes
            checks += 1
    return checks


def placement_witness():
    """Independent legal I8 dot operands at the inverse boundary."""
    large = LANES * 125 * 125
    small = 64 * 125 * 125 + 1
    partials = [large << 2, small, -large << 2] + [0] * 13
    on_product_grid = [v << -PRODUCT_UNIT for v in partials]
    assert max(large, small) < 1 << 22
    returned = [fp32(p, PRODUCT_UNIT) for p in on_product_grid]
    assert returned == on_product_grid
    local = fp32(sum(partials[:4]) << -PRODUCT_UNIT, PRODUCT_UNIT)
    remote = outside_inverse(returned)[0]
    assert local == 1_000_001 << -PRODUCT_UNIT and remote == 1_000_000 << -PRODUCT_UNIT
    return dict(local=local >> -PRODUCT_UNIT, remote=remote >> -PRODUCT_UNIT,
                largest_dot=large, span=2)


def summarize(rows):
    cases = {}
    for row in rows:
        for result in row["outcomes"]:
            key = "/".join(str(result[name]) for name in ("bits", "path", "observation", "mode"))
            entry = cases.setdefault(key, dict(
                count=0, total_metadata=0, total_metadata_with_selector=0, max_metadata=0, escapes=0, max_spread=0,
                widths={name: [0, 0, 0] for name in ("tile_floor", "fan_floor")},
                rounding=dict(local_changed=0, remote_changed=0, placement_changed=0, placement_peak=0),
                energies={placement: [[0, 0] for _ in range(3)] for placement in ("local", "remote", "exact")},
                admissions={placement: [[0, 0] for _ in range(3)] for placement in ("local", "remote", "exact")},
            ))
            entry["count"] += 1
            entry["total_metadata"] += result["metadata"]
            entry["total_metadata_with_selector"] += result["metadata_with_selector"]
            entry["max_metadata"] = max(entry["max_metadata"], result["metadata"])
            entry["escapes"] += result["escapes"]
            spread = max(result["headers"]) - min(result["headers"])
            entry["max_spread"] = max(entry["max_spread"], spread)
            for name, widths in (result["widths"] or {}).items():
                entry["widths"][name] = [max(a, b) for a, b in zip(entry["widths"][name], widths, strict=True)]
            for field in ("local_changed", "remote_changed", "placement_changed"):
                entry["rounding"][field] += result["rounding"][field]
            entry["rounding"]["placement_peak"] = max(entry["rounding"]["placement_peak"],
                                                      result["rounding"]["placement_peak"])
            for placement in ("local", "remote", "exact"):
                for j, (reference, error) in enumerate(result[placement]):
                    entry["energies"][placement][j][0] += reference
                    entry["energies"][placement][j][1] += error
                    for index, divisor in enumerate((16, 32)):
                        entry["admissions"][placement][j][index] += error * divisor**2 <= reference
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    tested = controls()
    _, basis = supports()
    rows = list(measure(json.loads(protocol), basis))
    payload = dict(protocol_sha256=sha256(protocol).hexdigest(), checked_width_cases=tested, rows=rows,
                   summary=summarize(rows), placement_witness=placement_witness(),
                   roundoff_unit=PRODUCT_UNIT)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scale-window.json.gz").write_bytes(
        gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), mtime=0))
    print(tested, len(rows), flush=True)


if __name__ == "__main__":
    main()
