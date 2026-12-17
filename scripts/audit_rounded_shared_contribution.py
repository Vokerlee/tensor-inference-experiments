"""Audit joint range propagation past two low-bit casts and a difference."""

import argparse
from bisect import bisect_left, bisect_right
from fractions import Fraction
import gzip
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from ltx_common_mode_gate import (
    ARCHIVE, AXIS, CAPTURE, COMMON, INVERSE, NATIVE, NATIVE_CAPTURE, PANEL,
    checked_file, load_array, read_files,
)


INT4 = tuple(range(-7, 8))
# E2M1 numerically decoded in units of half its external scale.
E2M1 = (-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12)
BOOKS = {"INT4": INT4, "E2M1": E2M1}
OPERATORS = (0, 1, 39)
SOURCE_ROWS = (0, 3, 5, 7)


def thresholds(book):
    return tuple(Fraction(a + b, 2) for a, b in zip(book, book[1:]))


def cast_sides(value, book, cuts):
    """Return the left limit, nearest-even value, and right limit in code units."""
    low = bisect_left(cuts, value)
    high = bisect_right(cuts, value)
    exact = high if (low - len(book) // 2) % 2 else low
    return book[low], book[exact], book[high]


def readout(left, right, relu):
    if relu:
        return max(0, right) - max(0, left)
    return right - left


def joint_ranges(left, right, lo, hi, book, cuts):
    """Closed-interval extrema for the plain and ReLU differences."""
    assert lo <= hi
    locations = {lo, hi}
    for arm in (left, right):
        first = bisect_left(cuts, arm + lo)
        last = bisect_right(cuts, arm + hi)
        locations.update(cut - arm for cut in cuts[first:last])
    values = ([], [])
    for shift in locations:
        a = cast_sides(left + shift, book, cuts)
        b = cast_sides(right + shift, book, cuts)
        start = 1 if shift == lo else 0
        end = 2 if shift == hi else 3
        for i in range(start, end):
            values[0].append(readout(a[i], b[i], False))
            values[1].append(readout(a[i], b[i], True))
    return tuple((min(row), max(row)) for row in values)


def box_ranges(left, right, lo, hi, book, cuts):
    a_lo, a_hi = (cast_sides(left + t, book, cuts)[1] for t in (lo, hi))
    b_lo, b_hi = (cast_sides(right + t, book, cuts)[1] for t in (lo, hi))
    return tuple((readout(a_hi, b_lo, relu), readout(a_lo, b_hi, relu))
                 for relu in (False, True))


def nearest_code(value, book):
    return book[min(range(len(book)), key=lambda i: (abs(value - book[i]),
                                                     (i - len(book) // 2) % 2))]


def oracle(left, right, lo, hi, book):
    points = {lo, hi}
    for arm in (left, right):
        for a, b in zip(book, book[1:]):
            boundary = (Fraction(a) + b) / 2 - arm
            if lo <= boundary <= hi:
                points.add(boundary)
    ordered = sorted(points)
    points.update((a + b) / 2 for a, b in zip(ordered, ordered[1:]))
    outputs = [(nearest_code(left + t, book), nearest_code(right + t, book)) for t in points]
    values = [[readout(a, b, relu) for a, b in outputs] for relu in (False, True)]
    return tuple((min(row), max(row)) for row in values)


def controls():
    exact = 0
    values = tuple(map(Fraction, (-9, -3, -1, 0, 1, 3, 9))) + (Fraction(1, 4),)
    for book in BOOKS.values():
        cuts = thresholds(book)
        for left, right, lo, hi in product(values, values, values[::2], values[1::2]):
            if lo <= hi:
                assert joint_ranges(left, right, lo, hi, book, cuts) == oracle(left, right, lo, hi, book)
                exact += 1
    # The only occurrence of the upper value is the coincident tie.
    assert joint_ranges(0, 1, Fraction(0), Fraction(1), INT4, thresholds(INT4))[0] == (1, 2)
    assert joint_ranges(0, 1, Fraction(1, 2), Fraction(1, 2), INT4, thresholds(INT4))[0] == (2, 2)
    return exact + 2


def covering_unit(peak, max_code):
    if not peak:
        return Fraction(1)
    ratio = peak / max_code
    unit = Fraction(2) ** (ratio.numerator.bit_length() - ratio.denominator.bit_length())
    if unit < ratio:
        unit *= 2
    assert unit / 2 < ratio <= unit
    return unit


def radius(interval, candidate):
    return max(abs(endpoint - candidate) for endpoint in interval)


def center(interval):
    return round(Fraction(sum(interval), 2))


def contrast_cast(lanes, book, cuts, operand_unit):
    contrasts = [b - a for pairs in lanes for a, b, _ in pairs]
    contrast_unit = covering_unit(max(map(abs, contrasts)), book[-1])
    metrics = {}
    for label, unit in (("same_unit", operand_unit), ("contrast_unit", contrast_unit)):
        normalized = [value / unit for value in contrasts]
        metrics[label] = dict(
            unit=str(unit),
            sse=sum(float((unit * (cast_sides(value, book, cuts)[1] - value)) ** 2)
                    for value in normalized),
            saturated=sum(abs(value) > book[-1] for value in normalized),
        )
    return metrics


def scaled_panel(lanes, book):
    cuts = thresholds(book)
    unit = covering_unit(max(abs(arm) for pairs in lanes for a, b, _ in pairs for arm in (a, b)), book[-1])
    results = [[dict(box=0, joint=0, joint_zero=0, realized_zero=0,
                     realized_center=0, narrower=0, admitted_lanes=0)
                for _ in range(5)] for _ in range(2)]
    squared, reference = [0.0, 0.0], [0.0, 0.0]
    saturated = 0
    for row in range(2):
        pairs = [(a / unit, b / unit, tuple(p / unit for p in planes)) for a, b, planes in
                 (lane[row] for lane in lanes)]
        extreme = [(min(group), max(group)) for group in zip(*(p for _, _, p in pairs), strict=True)]
        for a, b, components in pairs:
            truth = sum(components)
            known = 0
            saturated += (abs(a + truth) > book[-1]) + (abs(b + truth) > book[-1])
            full = [readout(cast_sides(a + truth, book, cuts)[1],
                            cast_sides(b + truth, book, cuts)[1], relu) for relu in (False, True)]
            for mode in range(2):
                reference_value = readout(a + truth, b + truth, mode)
                squared[mode] += float((unit * (full[mode] - reference_value)) ** 2)
                reference[mode] += float((unit * reference_value) ** 2)
            for depth in range(5):
                low = sum(item[0] for item in extreme[depth:]) + known
                high = sum(item[1] for item in extreme[depth:]) + known
                assert low <= truth <= high
                joint = joint_ranges(a, b, low, high, book, cuts)
                box = box_ranges(a, b, low, high, book, cuts)
                ua, ub = (cast_sides(x + known, book, cuts)[1] for x in (a, b))
                for mode in range(2):
                    lower, upper = joint[mode]
                    assert box[mode][0] <= lower <= full[mode] <= upper <= box[mode][1]
                    fill = readout(ua, ub, mode)
                    chosen = center(joint[mode])
                    values = results[mode][depth]
                    for key, bound in (
                        ("box", radius(box[mode], center(box[mode]))),
                        ("joint", radius(joint[mode], chosen)),
                        ("joint_zero", radius(joint[mode], fill)),
                        ("realized_zero", abs(full[mode] - fill)),
                        ("realized_center", abs(full[mode] - chosen)),
                    ):
                        values[key] = max(values[key], bound)
                    values["narrower"] += (upper - lower < box[mode][1] - box[mode][0])
                    values["admitted_lanes"] += lower == upper
                    assert abs(full[mode] - chosen) <= radius(joint[mode], chosen) <= radius(joint[mode], fill)
                if depth < 4:
                    known += components[depth]
    for mode in results:
        assert mode[-1]["box"] == mode[-1]["joint"] == mode[-1]["joint_zero"] == 0
    return dict(unit=str(unit), results=results, full_quantization_sse=squared,
                unrounded_reference_energy=reference, saturated=saturated,
                contrast_cast=contrast_cast(lanes, book, cuts, unit))


def inspect(operator, archive_names, native_names):
    operands_file = f"{CAPTURE}/operator{operator:03d}-spatial-f2-operands.npz"
    bias_file = f"{NATIVE_CAPTURE}/call{operator:03d}.npz"
    with ZipFile(checked_file(ARCHIVE, operands_file, archive_names)) as source:
        (planes, rows, channels), data = load_array(source, "plane_products", "<f4")
        dims, axis = load_array(source, "inverse_axis", "<f4")
        assert dims == (2, 4) and tuple(axis) == AXIS[0] + AXIS[1]
        assert planes == 16 and rows % 8 == 0
    with ZipFile(checked_file(NATIVE, bias_file, native_names)) as source:
        dims, bias = load_array(source, "bias", "<f4")
        assert dims == (channels,)
    records = []
    for row in SOURCE_ROWS:
        start = row * (rows // 8) * channels
        for panel in range(min(2, channels // PANEL)):
            lanes = []
            for c in range(panel * PANEL, (panel + 1) * PANEL):
                products = [Fraction(data[start + p * rows * channels + c]) for p in range(16)]
                bias_value = Fraction(bias[c])
                known = [bias_value + sum(products[p] * sign for p, sign in weights if p not in COMMON)
                         for weights in INVERSE]
                lanes.append([(known[2 * y], known[2 * y + 1],
                               tuple(products[p] * sign for p, sign in zip(COMMON, axis, strict=True)))
                              for y, axis in enumerate(AXIS)])
            records.append(dict(operator=operator, row=row, panel=panel,
                                modes={name: scaled_panel(lanes, book) for name, book in BOOKS.items()}))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = controls()
    archive_names, native_names = read_files(ARCHIVE), read_files(NATIVE)
    records = []
    for operator in OPERATORS:
        records.extend(inspect(operator, archive_names, native_names))
        print(f"operator {operator} complete", flush=True)
    assert len(records) == 20
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(controls=cases, records=records)
    args.output.write_bytes(gzip.compress(json.dumps(payload, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
