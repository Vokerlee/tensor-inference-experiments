"""An explicit 65-byte program for the finite delayed-activation profiles."""

import argparse
from bisect import bisect_right
from fractions import Fraction as F
import json
from pathlib import Path


PREFIX = (Path(__file__).resolve().parents[1] / "reports" / "statistics"
          / "2026-12-25-activation-lift" / "prefix.json")
WIDTHS = (4,) * 115 + (5,) * 12
BINS = {4: [9] * 12 + [8] * 4, 5: [5] * 12 + [4] * 20}
PROBES = 21


def profile(v):
    codes = []
    for n in range(171, 192):
        exact = F(n, 64 * 56)
        # All positive anchors here have exponent -5. The FP16 gap is 2^-15.
        assert F(1, 32) < exact < F(1, 16)
        units = -(-exact.numerator * 32768 // exact.denominator)
        codes.append(round(v / F(3 * units, 32768)))
    return tuple(codes)


def codebook(profiles, bits):
    ends = []
    for length in BINS[bits]:
        ends.append((ends[-1] if ends else 0) + length)
    assert ends[-1] == 140 and len(ends) == 1 << bits
    buckets = [[] for _ in ends]
    indices = []
    for p in profiles:
        key = bisect_right(ends, sum(p))
        buckets[key].append(p)
        indices.append(key)
    means, medians = [], []
    for bucket in buckets:
        if not bucket:
            bucket = [(0,) * PROBES]
        means.append(tuple(F(sum(c), len(c)) for c in zip(*bucket)))
        medians.append(bucket[len(bucket) // 2])
    return indices, means, medians


def pack(values, tables):
    packet = 0
    for v, width in zip(values, WIDTHS, strict=True):
        index = tables[width][0][v]
        packet = (packet << width) | index
    return packet.to_bytes(65, "big")


def unpack(packet, tables, probe, field):
    assert len(packet) == 65
    value = int.from_bytes(packet, "big")
    decoded = []
    for width in reversed(WIDTHS):
        index = value & ((1 << width) - 1)
        value >>= width
        decoded.append(tables[width][field][index][probe])
    assert not value
    return decoded[::-1]


def verify(profiles):
    assert len(profiles) == len(set(profiles)) == 132
    for i, x in enumerate(profiles):
        assert 0 <= sum(x) <= 139
        for y in profiles[i + 1:]:
            changes = [b - a for a, b in zip(x, y, strict=True)]
            assert min(changes) >= 0 and sum(changes) > 0
            if sum(changes) <= 8:
                assert max(changes) == 1
    # Lower bounds using only integer inequalities after exponentiating.
    assert 44 ** 127 > 2 ** (520 + 42 * 4)
    assert 396 ** 96 > 5 ** 96 * 2 ** (520 + 84)
    tables = {width: codebook(profiles, width) for width in BINS}
    totals = {1: F(0), 2: F(0)}
    # Coordinatewise distortion is additive. Cycles give each position
    # its complete marginal, despite the input rows not being independent.
    for shift in range(len(profiles)):
        values = [(shift + j) % len(profiles) for j in range(len(WIDTHS))]
        payload = pack(values, tables)
        for probe in range(PROBES):
            for field in totals:
                result = unpack(payload, tables, probe, field)
                for j, width in enumerate(WIDTHS):
                    expected = tables[width][field][tables[width][0][values[j]]][probe]
                    assert expected == result[j]
                    totals[field] += (result[j] - profiles[values[j]][probe]) ** 2
    assert totals[1] <= 115 * 202 + 12 * 98
    assert totals[2] <= 115 * 304 + 12 * 152
    return {name: str(totals[i] / (len(profiles) * PROBES))
            for i, name in ((1, "mean_response"), (2, "median_response"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = json.loads(PREFIX.read_text())["moderate"]["representatives"]
    result = verify([profile(F(v)) for v in values])
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
