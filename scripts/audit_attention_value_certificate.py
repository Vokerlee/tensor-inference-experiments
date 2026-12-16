"""Reproduce the unsigned quantization and audit attention output intervals."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from itertools import product
import json
from math import isqrt
from pathlib import Path

from attention_value_certificate import PROTOCOL, heads


CONTROLS = ("global_range", "tile_range", "tile_moments", "position_moments", "pivot_moments")


def residual(row, width, bits):
    cap = 2 ** bits - 1
    result = []
    for i in range(0, len(row), width):
        tile = row[i:i + width]
        step = 1
        while step * cap < max(tile):
            step *= 2
        result.extend(step * round(Fraction(x, step)) - x for x in tile)
    return result


def summarize(v, spans):
    out = []
    for span in spans:
        moments = []
        n = len(span)
        for column in zip(*(v[i] for i in span), strict=True):
            mass = sum(column)
            variance = sum((n*x - mass)**2 for x in column) // n
            moments.append((min(column), max(column), mass, variance))
        out.append((span, moments))
    return out


def partition(v, width):
    tiles, first, second, tags = [], [], [], []
    for start in range(0, len(v), width):
        rows = list(range(start, min(start + width, len(v))))
        tiles.append(rows)
        n = len(rows)
        if n == 1:
            first.append(rows)
            second.append(rows)
            continue
        columns = list(zip(*(v[i] for i in rows), strict=True))
        energies = [n * sum(x*x for x in col) - sum(col)**2 for col in columns]
        chosen = energies.index(max(energies))
        ranks = sorted(zip(columns[chosen], rows, strict=True))
        low = [index for _, index in ranks[:n // 2]]
        high = sorted(set(rows) - set(low))
        first.extend([rows[:n // 2], rows[n // 2:]])
        second.extend([low, high])
        tags.append([chosen, low])
    return summarize(v, tiles), summarize(v, first), summarize(v, second), tags


def enclosure(errors, summary, use_moments):
    pooled = [[0] * len(summary[0][1]), [0] * len(summary[0][1])]
    for positions, values in summary:
        local = [errors[j] for j in positions]
        signed = sum(local)
        absolute = sum(map(abs, local))
        n = len(local)
        centered = sum((n*x - signed)**2 for x in local) // n
        for coord, (low, high, mass, dispersion) in enumerate(values):
            center = signed * (low + high)
            margin = absolute * (high - low)
            assert (center - margin) % 2 == 0
            bounds = [(center - margin) // 2, (center + margin) // 2]
            if use_moments:
                token = centered * dispersion
                slack = 1 + isqrt(token - 1) if token else 0
                bounds[0] = max(bounds[0], (signed * mass - slack) // n)
                bounds[1] = min(bounds[1], (signed * mass + slack + n - 1) // n)
            pooled[0][coord] += bounds[0]
            pooled[1][coord] += bounds[1]
    return pooled


def finite_witness():
    p = [32, 9, 9, 7, 7]
    e = residual(p, 5, 4)
    assert e == [0, -1, -1, 1, 1]
    v_a = [[v] for v in (1, -1, -1, 1, 1)]
    v_b = [[v] for v in (1, -1, 1, -1, 1)]
    a = summarize(v_a, [list(range(5))])
    b = summarize(v_b, [list(range(5))])
    assert a == b
    product_a = sum(x * q[0] for x, q in zip(e, v_a, strict=True))
    product_b = sum(x * q[0] for x, q in zip(e, v_b, strict=True))
    assert product_a == 4 and product_b == 0
    for data, value in ((v_a, product_a), (v_b, product_b)):
        tags = [[i for i, row in enumerate(data) if row[0] == side] for side in (-1, 1)]
        assert enclosure(e, summarize(data, tags), True) == [[value], [value]]
    return {"probability_ticks": p, "probability_denominator": 64, "errors": e,
            "values_a": v_a, "values_b": v_b, "output_error_ticks": [4, 0],
            "common_source_scale_ticks": 64, "tolerance_ticks": 1}


def examine(replay, p, v, arrays, spec, counts, examples):
    columns = list(zip(*v, strict=True))
    amplitude = max(max(map(abs, col)) for col in columns)
    for query, (row, chosen) in enumerate(zip(p, replay["rows"], strict=True)):
        width, bits = replay["tile"], replay["bits"]
        assert (chosen["tile"], chosen["bits"]) == (width, bits)
        e = residual(row, width, bits)
        oracle = [sum(ei * vi for ei, vi in zip(e, column, strict=True)) for column in columns]
        assert oracle == chosen["exact"]
        source_scale = sum(row) * amplitude
        assert source_scale == chosen["source_scale"]
        max_error = max(map(abs, oracle))
        upper = {}
        for method, (metadata, centered) in zip(CONTROLS, arrays, strict=True):
            checked = enclosure(e, metadata, centered)
            assert checked == chosen["boxes"][method]
            lower, higher = checked
            assert all(a <= e <= b for a, e, b in zip(lower, oracle, higher, strict=True))
            upper[method] = max(max(map(abs, lower)), max(map(abs, higher)))
        assert upper["tile_moments"] <= upper["tile_range"] <= upper["global_range"]
        counts["validated_output_coordinates"] += len(oracle)
        counts["pivot_vs_position_bound_strict"] += upper["pivot_moments"] < upper["position_moments"]
        counts["position_vs_pivot_bound_strict"] += upper["position_moments"] < upper["pivot_moments"]
        for k in spec["tolerance_denominators"]:
            key = f"{width}/{bits}/{k}"
            counts[key + "/rows"] += 1
            counts[key + "/realized"] += max_error * k <= source_scale
            for name, bound in upper.items():
                counts[key + "/" + name] += bound * k <= source_scale
            if upper["pivot_moments"] * k <= source_scale < upper["tile_moments"] * k:
                examples.setdefault(key + "/pivot_gain",
                                    dict(head=replay["head"], query=query, realized=[max_error, source_scale],
                                         method_bounds={name: [bound, source_scale] for name, bound in upper.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    output = parser.parse_args().directory
    spec = json.loads(PROTOCOL.read_bytes())
    it = iter(json.loads(gzip.decompress((output / "summary.json.gz").read_bytes()))["cases"])
    counts = Counter()
    examples = {}
    for key, p, v, ep, ev in heads(spec):
        global_data = summarize(v, [list(range(len(v)))])
        partitions = {width: partition(v, width) for width in spec["key_tiles"]}
        for width, bits in product(spec["key_tiles"], spec["probability_bits"]):
            row = next(it)
            assert row["head"] == key and row["tile"] == width and row["bits"] == bits
            assert row["keys"] == len(v) and row["scale_exponent"] == ep + ev
            tile, positional, feature, tags = partitions[width]
            assert tags == row["pivot_tags"]
            arrays = [(global_data, False), (tile, False), (tile, True), (positional, True), (feature, True)]
            examine(row, p, v, arrays, spec, counts, examples)
    assert next(it, None) is None
    report = dict(counts=counts, finite_witness=finite_witness(), examples=examples)
    (output / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "examples"}), flush=True)


if __name__ == "__main__":
    main()
