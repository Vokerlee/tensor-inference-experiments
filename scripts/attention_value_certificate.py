"""Certify a low-bit probability operand before the attention value product."""

import argparse
import gzip
from hashlib import sha256
import io
from itertools import product
import json
from math import isqrt
from pathlib import Path
import struct
from zipfile import ZipFile

from whole_receiver_bounds import fixed
from whole_receiver_data import npy


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/attention-value-certificate-20261216/protocol.json"
CAPTURE = ROOT / "reports/statistics/2026-12-04-attention-mass-transfer/results/attention-mass-transfer-v2-20261204"


def array(archive, tag):
    header, data = npy(archive.read(tag + ".npy"))
    rows, cols = header["shape"]
    assert header["descr"] == "<f4" and len(data) == rows * cols * 4
    return fixed(list(struct.iter_unpack(f"<{cols}f", data)))


def heads(spec):
    for resolution, digest in spec["captures"].items():
        payload = (CAPTURE / f"resolution-{resolution}.npz").read_bytes()
        assert sha256(payload).hexdigest() == digest
        with ZipFile(io.BytesIO(payload)) as archive:
            for call, head in product(spec["calls"], spec["heads"]):
                tag = f"call{call}-head{head}"
                p, ep = array(archive, tag + "-p")
                v, ev = array(archive, tag + "-v")
                assert len(p) == 4 and len(p[0]) == len(v) and len(v[0]) == 64
                assert all(x >= 0 for row in p for x in row) and all(sum(row) > 0 for row in p)
                yield [int(resolution), call, head], p, v, ep, ev


def codes(probabilities, bits, width):
    cap = (1 << bits) - 1
    errors = []
    for start in range(0, len(probabilities), width):
        tile = probabilities[start:start + width]
        needed = (max(tile) + cap - 1) // cap
        step = 1 << (max(1, needed) - 1).bit_length()
        for value in tile:
            whole, residual = divmod(value, step)
            bump = 2 * residual > step or (2 * residual == step and whole % 2)
            code = whole + bump
            assert 0 <= code <= cap
            errors.append(code * step - value)
    return errors


def value_summary(v, rows):
    columns = zip(*(v[i] for i in rows), strict=True)
    result = []
    for col in columns:
        total = sum(col)
        dispersion = len(rows) * sum(x*x for x in col) - total*total
        result.append((min(col), max(col), total, dispersion))
    return rows, result


def plans(v, width):
    tiles, halves, pivots, tags = [], [], [], []
    for start in range(0, len(v), width):
        indices = list(range(start, min(start + width, len(v))))
        summary = value_summary(v, indices)
        tiles.append(summary)
        if len(indices) == 1:
            halves.append(summary)
            pivots.append(summary)
        else:
            pivot = max(range(len(v[0])), key=lambda j: summary[1][j][3])
            ordered = sorted(indices, key=lambda i: (v[i][pivot], i))
            half = len(indices) // 2
            halves.extend(value_summary(v, group) for group in (indices[:half], indices[half:]))
            pivots.extend(value_summary(v, group) for group in (ordered[:half], ordered[half:]))
            tags.append([pivot, ordered[:half]])
    return tiles, halves, pivots, tags


def interval(errors, groups, centered):
    width = len(groups[0][1])
    lower = [0] * width
    upper = [0] * width
    for positions, values in groups:
        local = [errors[i] for i in positions]
        n = len(local)
        signed = sum(local)
        positive = sum(max(0, x) for x in local)
        negative = positive - signed
        square = n * sum(x*x for x in local) - signed*signed
        for j, (lo, hi, total, spread) in enumerate(values):
            low = lo * positive - hi * negative
            high = hi * positive - lo * negative
            if centered:
                energy = square * spread
                radius = isqrt(energy)
                radius += radius*radius != energy
                low = max(low, (signed * total - radius) // n)
                high = min(high, -(-(signed * total + radius) // n))
            lower[j] += low
            upper[j] += high
    return [lower, upper]


def bounds(p, v, width, bits, global_stats, tiles, halves, pivots):
    error = codes(p, bits, width)
    exact = [sum(x * a for x, a in zip(error, col, strict=True)) for col in zip(*v, strict=True)]
    source = {
        "global_range": interval(error, [global_stats], False),
        "tile_range": interval(error, tiles, False),
        "tile_moments": interval(error, tiles, True),
        "position_moments": interval(error, halves, True),
        "pivot_moments": interval(error, pivots, True),
    }
    return dict(exact=exact, boxes=source, source_scale=sum(p) * max(max(map(abs, row)) for row in v),
                bits=bits, tile=width)


def collect(spec):
    results = []
    for key, p, v, ep, ev in heads(spec):
        global_stats = value_summary(v, list(range(len(v))))
        by_width = {width: plans(v, width) for width in spec["key_tiles"]}
        for width, bits in product(spec["key_tiles"], spec["probability_bits"]):
            tiles, halves, pivots, tags = by_width[width]
            rows = [bounds(row, v, width, bits, global_stats, tiles, halves, pivots) for row in p]
            results.append(dict(head=key, scale_exponent=ep + ev, keys=len(v), tile=width, bits=bits,
                                pivot_tags=tags, rows=rows))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    spec = json.loads(PROTOCOL.read_bytes())
    data = collect(spec)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps({"cases": data}, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps({"head_settings": len(data), "row_settings": sum(len(row["rows"]) for row in data)}))


if __name__ == "__main__":
    main()
