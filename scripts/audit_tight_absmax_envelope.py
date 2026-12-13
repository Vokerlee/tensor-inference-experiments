"""Independent complete polygon-vertex oracle and rational IEEE control replay.

No candidate, producer or numerical package imports. The native controls model
specified IEEE operations; they are not conformance tests of an installed NumPy
backend, physical hardware, or the receiving matrix multiplication.
"""

import argparse
import copy
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys


def integer_rne(value):
    lower = value.numerator // value.denominator
    residual = value - lower
    return lower + (residual > F(1, 2) or (residual == F(1, 2) and lower % 2 == 1))


def error_at(values, q):
    maximum = max(map(abs, values))
    if not maximum:
        return F(0)
    step = maximum / q
    return max(abs(x - step * integer_rne(x / step)) for x in values)


def polygon_oracle(box, q):
    """Enumerate all zero/midpoint rays and all polygon boundary intersections."""
    if len(box) == 1:
        return F(0)
    lows = [F(0) if a <= 0 <= b else min(abs(a), abs(b)) for a, b in box]
    highs = [max(abs(a), abs(b)) for a, b in box]
    best = F(0)
    for i, (a, d) in enumerate(zip(lows, highs)):
        lower = max(a, max(lows[:i] + lows[i + 1:]))
        upper = max(highs[:i] + highs[i + 1:])
        if not upper or lower > upper:
            continue
        points = {(t, x) for t in (lower, upper) for x in (a, min(d, t))}
        if lower <= d <= upper:
            points.add((d, d))
        for numerator in range(2 * q + 1):
            ratio = F(numerator, 2 * q)
            for t in (lower, upper):
                points.add((t, ratio * t))
            if ratio:
                for x in (a, d):
                    points.add((x / ratio, x))
        for t, x in points:
            if t > 0 and lower <= t <= upper and a <= x <= min(d, t):
                step = t / q
                best = max(best, abs(x - step * integer_rne(x / step)))
    return best


def validate(row, specification):
    identifier, q, box = specification
    assert row["id"] == identifier and type(row["q"]) is int and row["q"] == q
    assert row["relation"] == "cartesian-real"
    assert row["intervals"] == [[str(F(a)), str(F(b))] for a, b in box]
    box = tuple((F(a), F(b)) for a, b in box)
    witness = tuple(map(F, row["witness"]))
    assert len(witness) == len(box) and all(a <= x <= b for x, (a, b) in zip(witness, box))
    oracle = polygon_oracle(box, q)
    assert F(row["error"]) == oracle == error_at(witness, q)
    halfstep = max(max(abs(a), abs(b)) for a, b in box) / (2 * q)
    assert F(row["halfstep"]) == halfstep and oracle <= halfstep
    assert type(row["endpoint_residuals"]) is int and 0 <= row["endpoint_residuals"] <= 4 * len(box)
    assert type(row["midpoint_tests"]) is int and 0 <= row["midpoint_tests"] <= len(box)


def power(exponent):
    return F(2**exponent) if exponent >= 0 else F(1, 2**-exponent)


def exponent(value):
    result = value.numerator.bit_length() - value.denominator.bit_length()
    return result - (value < power(result))


def binary_rne(value, precision=24, minimum=-126, maximum=127):
    value = F(value)
    if not value:
        return value
    sign = -1 if value < 0 else 1
    value = abs(value)
    step = power(max(minimum, exponent(value)) - precision + 1)
    result = integer_rne(value / step) * step
    largest = (2**precision - 1) * power(maximum - precision + 1)
    if result > largest:
        raise OverflowError("RNE result is outside finite range")
    return sign * result


def adjacent32(value, upward):
    assert value > 0 and binary_rne(value) == value
    e = exponent(value)
    step = power(max(-126, e) - 23)
    if not upward and value == power(e) and e > -126:
        step /= 2
    return value + step if upward else value - step


def exact_ceil32(value):
    assert value >= power(-126)
    step = power(exponent(value) - 23)
    ratio = value / step
    return -(-ratio.numerator // ratio.denominator) * step


def native_encode(values, q):
    values = tuple(map(F, values))
    assert values and all(binary_rne(x) == x for x in values)
    maximum = max(map(abs, values))
    assert maximum and maximum / q >= power(-126)
    divided = binary_rne(maximum / q, 53, -1022, 1023)
    step = binary_rne(divided)
    if step < divided:
        step = adjacent32(step, True)
    assert step == exact_ceil32(maximum / q)
    codes = [integer_rne(binary_rne(x / step)) for x in values]
    assert max(map(abs, codes)) <= q
    decoded = [binary_rne(step * k) for k in codes]
    errors = [abs(x - y) for x, y in zip(values, decoded)]
    return dict(values=list(map(str, values)), scale=str(step), codes=codes,
                decoded=list(map(str, decoded)), errors=list(map(str, errors)), error=str(max(errors)))


def native_controls():
    rows, rejected = [], []
    for q in (1, 2, 3, 7, 127, 255):
        for e in (-126, -20, 0, 20, 110):
            base = q * power(e)
            for maximum in (adjacent32(base, False), base, adjacent32(base, True)):
                if maximum / q < power(-126):
                    rejected.append(dict(q=q, maximum=str(maximum), reason="subnormal-scale-domain"))
                    continue
                step = exact_ceil32(maximum / q)
                values = {F(0), maximum, -maximum, binary_rne(maximum / 3), -binary_rne(maximum / 3)}
                for k in sorted({0, min(1, q - 1), q // 2, q - 1}):
                    midpoint = binary_rne(step * (k + F(1, 2)))
                    if midpoint:
                        for x in (adjacent32(midpoint, False), midpoint, adjacent32(midpoint, True)):
                            if abs(x) <= maximum:
                                values.update((x, -x))
                record = native_encode(tuple(sorted(values)), q)
                ideal = maximum / q
                margin = 8 * power(-24) * maximum + 2 * power(-149)
                ideal_errors = [abs(x - ideal * integer_rne(x / ideal)) for x in sorted(values)]
                assert all(abs(F(actual) - expected) <= margin
                           for actual, expected in zip(record["errors"], ideal_errors))
                record.update(q=q, maximum=str(maximum), ideal_errors=list(map(str, ideal_errors)), margin=str(margin))
                rows.append(record)
    nested = []
    for z in (F(1), F(129, 128)):
        assert binary_rne(z, 8, -126, 127) == z
        child, parent = native_encode((z, 2), 127), native_encode((z, 2, 127), 127)
        flags = [F(r["error"]) > F(3, 512) for r in (child, parent)]
        assert flags == ([True, False] if z == 1 else [False, True])
        nested.append(dict(z=str(z), child=child, parent=parent, failures=flags))
    negative = -integer_rne(-F(1, 2))
    zero_point = integer_rne(F(1, 2) - 1) + 1
    assert (negative, zero_point) == (0, 1)
    return dict(rows=rows, rejected=rejected, nested=nested,
                midpoint=dict(input="1/2", negative_scale=negative, unit_zero_point=zero_point,
                              equal_error="1/2", equal_data=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    inputs = json.loads((directory / "inputs.json").read_text())
    assert inputs == dict(q=[1, 2, 3, 7, 127], signed=["-2", "-1", "-1/2", "0", "1/2", "1", "2"],
                          positive=["0", "1/2", "1"], relation="cartesian-real",
                          native_q=[1, 2, 3, 7, 127, 255], native_exponents=[-126, -20, 0, 20, 110])
    expected = []
    for q in inputs["q"]:
        for size in (1, 2, 3):
            points = list(map(F, inputs["signed" if size < 3 else "positive"]))
            intervals = [(a, b) for a in points for b in points if a <= b]
            expected.extend((f"grid-{q}-{size}-{j}", q, box)
                            for j, box in enumerate(product(intervals, repeat=size)))
    expected.extend((
        ("interior-real", 7, ((1, 1), (F(11, 10), F(13, 10)))),
        ("nested-child", 127, ((1, F(129, 128)), (2, 2))),
        ("nested-parent", 127, ((1, F(129, 128)), (2, 2), (127, 127))),
        ("width128", 127, ((0, 1),) * 128),
        ("unique-large-owner", 127, ((0, 1),) * 127 + ((127, 127),)),
    ))
    rows = json.loads((directory / "envelopes.json").read_text())
    assert len(rows) == len(expected) == 5145
    for row, specification in zip(rows, expected, strict=True):
        validate(row, specification)
    corruptions = []
    for key, value in (("error", "1"), ("witness", ["-3"]), ("q", 2), ("endpoint_residuals", 5)):
        bad = copy.deepcopy(rows[0])
        bad[key] = value
        try:
            validate(bad, expected[0])
        except AssertionError:
            corruptions.append(key)
        else:
            raise AssertionError(f"Accepted corruption {key}")
    native = native_controls()
    (directory / "native.json").write_text(json.dumps(native, separators=(",", ":")) + "\n")
    audit = dict(passed=True, rows=len(rows), oracle="all zero and midpoint polygon vertices",
                 native_groups=len(native["rows"]), native_values=sum(len(r["values"]) for r in native["rows"]),
                 scale_rejections=len(native["rejected"]), nested_states=len(native["nested"]),
                 equal_grid_unequal_data=True, corruptions_rejected=corruptions,
                 forbidden_imports={name: name in sys.modules for name in
                                    ("tight_absmax_envelope", "probe_tight_absmax_envelope", "numpy", "torch")})
    assert not any(audit["forbidden_imports"].values())
    (directory / "audit.json").write_text(json.dumps(audit, separators=(",", ":")) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
