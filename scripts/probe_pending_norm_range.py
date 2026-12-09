"""Bounded constructed tests of pending-normalization range summaries.

No model execution, GPU timing, energy measurement or neural quality claim.
All rational arithmetic is an oracle for the declared finite scalar operator.
"""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import random
import struct

from experiment_evidence import source_provenance
from pending_norm_range import (
    MAX_FINITE, MIN_SUBNORMAL, binary32, enclosure, logical_costs, merge,
    output_value, power_two, scale_exponent, summarize,
)


ROOT = Path(__file__).resolve().parents[1]


def cases():
    for row in product((-1, 0, 1), repeat=4):
        for gain_kind, shift_kind, reciprocal in product(range(3), range(3), (Fraction(1, 2), Fraction(1), Fraction(2))):
            gains = ((1, 1, 1, 1), (1, -1, 2, -2), (0, 1, 0, -1))[gain_kind]
            shifts = ((0, 0, 0, 0), (0, 1, -1, 0), (1, -1, 1, -1))[shift_kind]
            yield "grid", tuple(map(Fraction, row)), tuple(map(Fraction, gains)), tuple(map(Fraction, shifts)), reciprocal, 2
    generator = random.Random(20261209)
    for number in range(12):
        centered = tuple(Fraction(generator.randint(-8192, 8192), 4096) for _ in range(64))
        gains = tuple(Fraction(generator.randint(-256, 256), 128) for _ in range(64))
        shifts = tuple(Fraction(generator.randint(-128, 128), 128) for _ in range(64))
        reciprocal = Fraction((1, 3, 5)[number % 3], (2, 4, 8)[number % 3])
        for bins in (1, 4, 16):
            yield "constructed64", centered, gains, shifts, reciprocal, bins
    edge_rows = (
        ("pot_boundary", (127, -127), (1, 1), (0, 0), 1),
        ("below_boundary", (Fraction(126), Fraction(-126)), (1, 1), (0, 0), 1),
        ("subnormal", (MIN_SUBNORMAL, -MIN_SUBNORMAL), (1, -1), (0, 0), Fraction(1, 2)),
        ("cancellation", (8192, -8192), (1, 1), (-8192, 8192), 1),
        ("weighted_rounding", (Fraction(65537, 65536), Fraction(-65539, 65536)),
         (Fraction(255, 128), Fraction(-257, 128)), (Fraction(1, 128), Fraction(-1, 128)), Fraction(65537, 65536)),
    )
    for name, row, gains, shifts, reciprocal in edge_rows:
        yield name, tuple(map(Fraction, row)), tuple(map(Fraction, gains)), tuple(map(Fraction, shifts)), Fraction(reciprocal), 1


def real_width_check(centered, gains, shifts, reciprocal, bins):
    """Independent exact-real extrema; not a finite-operator identity claim."""
    low, high = min(shifts), max(shifts)
    groups = {}
    for index, shift in enumerate(shifts):
        key = 0 if low == high else min(bins - 1, int((shift - low) * bins / (high - low)))
        groups.setdefault(key, []).append(index)
    upper = lower = width = Fraction(0)
    for indices in groups.values():
        q = {index: centered[index] * gains[index] for index in indices}
        q_low, q_high = min(q.values()), max(q.values())
        b_low, b_high = min(shifts[index] for index in indices), max(shifts[index] for index in indices)
        upper = max(upper, abs(reciprocal * q_low + b_low), abs(reciprocal * q_high + b_high))
        width = max(width, b_high - b_low)
        for index in indices:
            if q[index] in (q_low, q_high):
                lower = max(lower, abs(reciprocal * q[index] + shifts[index]))
    actual = max(abs(reciprocal * d * g + b) for d, g, b in zip(centered, gains, shifts, strict=True))
    assert lower <= actual <= upper and upper - lower <= width


def rounding_checks():
    checks = 0
    # Exact half-ULPs, negative ties, subnormals and binade boundaries.
    for exponent, integer in product((-149, -148, -126, -24, 0, 24, 126), (-3, -2, -1, 0, 1, 2, 3)):
        value = Fraction(integer, 2) * power_two(exponent)
        down, near, up = (binary32(value, mode) for mode in ("down", "nearest", "up"))
        assert down <= value <= up and near in (down, up)
        assert binary32(-value) == -near
        assert binary32(-value, "up") == -down
        checks += 1
    # Independent host conversion at exact binary64-representable FP32 ties.
    for value in (Fraction(1) + power_two(-24), Fraction(1) + 3 * power_two(-24),
                  Fraction(-1) - power_two(-24), MIN_SUBNORMAL / 2,
                  3 * MIN_SUBNORMAL / 2, Fraction(2) - power_two(-24)):
        expected = Fraction(struct.unpack("<f", struct.pack("<f", float(value)))[0])
        assert binary32(value) == expected
        checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, "pending_norm_range.py",
                                          "experiment_evidence.py", "array_evidence_audit.py"))
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    arithmetic_checks = rounding_checks()
    records = []
    for name, centered, gains, shifts, reciprocal, bins in cases():
        summary = summarize(centered, gains, shifts, bins)
        even = summarize(centered, gains, shifts, bins, tuple(range(0, len(centered), 2)))
        odd = summarize(centered, gains, shifts, bins, tuple(range(1, len(centered), 2)))
        assert merge(even, odd) == merge(odd, even) == summary
        estimate = enclosure(summary, centered, gains, shifts, reciprocal)
        values = tuple(output_value(d, g, b, reciprocal) for d, g, b in zip(centered, gains, shifts, strict=True))
        maximum = max(map(abs, values))
        assert estimate["lower"] <= maximum <= estimate["upper"]
        reference_scale = scale_exponent(maximum)
        if estimate["admitted"]:
            assert estimate["lower_scale"] == reference_scale
        real_width_check(centered, gains, shifts, reciprocal, bins)
        records.append(dict(name=name, centered=list(map(str, centered)),
                            gains=list(map(str, gains)), shifts=list(map(str, shifts)),
                            reciprocal=str(reciprocal), bins=bins, maximum=str(maximum),
                            reference_scale=reference_scale,
                            **{key: str(value) if isinstance(value, Fraction) else value
                               for key, value in estimate.items()}))
    # Unsupported arithmetic must not silently produce an admitted scale.
    overflow_rejected = 0
    for row, gain, reciprocal in ((MAX_FINITE, Fraction(1), Fraction(2)),
                                  (MAX_FINITE, Fraction(2), Fraction(1))):
        try:
            summary = summarize((row,), (gain,), (Fraction(0),), 1)
            enclosure(summary, (row,), (gain,), (Fraction(0),), reciprocal)
        except OverflowError:
            overflow_rejected += 1
    assert overflow_rejected == 2
    totals = {}
    for name in sorted({record["name"] for record in records}):
        rows = [record for record in records if record["name"] == name]
        totals[name] = dict(rows=len(rows), admitted=sum(row["admitted"] for row in rows),
                           fallback=sum(not row["admitted"] for row in rows),
                           conservative_scale_excess_histogram=dict(Counter(
                               str(row["upper_scale"] - row["reference_scale"])
                               for row in rows if row["reference_scale"] is not None)))
    result = dict(status="complete", scope=__doc__, **provenance,
                  arithmetic_checks=arithmetic_checks, overflow_rejections=overflow_rejected,
                  cases=records, totals=totals,
                  costs=[logical_costs(width, bins) for width in (128, 1024, 4096) for bins in (1, 4, 16)])
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status="complete", rows=len(records), arithmetic_checks=arithmetic_checks,
                          overflow_rejections=overflow_rejected, totals=totals)))


if __name__ == "__main__":
    main()
