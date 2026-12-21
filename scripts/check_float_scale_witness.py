"""Check which floating-point source errors survive a selected coarse scale."""

import argparse
from bisect import bisect_right
from fractions import Fraction
import json
from pathlib import Path
import struct

from check_shared_dyadic_error import rounded
from conv_lattice_promotion import UNIT, raw_integer


FORMATS = {"bf16": (8, 7), "fp16": (5, 10)}
COARSE_EXPONENTS = (-8, -3, 0, 3, 7)


def finite_magnitudes(exponent_bits, fraction_bits):
    bias = (1 << (exponent_bits - 1)) - 1
    hidden = 1 << fraction_bits
    for exponent in range((1 << exponent_bits) - 1):
        unit = 1 << (max(exponent, 1) - bias - fraction_bits - UNIT)
        for fraction in range(hidden):
            significand = fraction + (hidden if exponent else 0)
            yield significand * unit


def reference(exponent_bits, fraction_bits):
    count = ((1 << exponent_bits) - 1) << fraction_bits
    if exponent_bits == 8:
        return [raw_integer(word) for word in range(count)]
    values = []
    for word in range(count):
        value = struct.unpack(">e", word.to_bytes(2, "big"))[0]
        numerator, denominator = value.as_integer_ratio()
        values.append(numerator * ((1 << -UNIT) // denominator))
    return values


def normalized(value, unit):
    return str(Fraction(value, unit))


def error_extrema(values, step, unit):
    low = high = None
    for value in values:
        pair = (rounded(value, step) - value, value)
        low = pair if low is None else min(low, pair)
        high = pair if high is None else max(high, pair)
    assert low is not None
    return dict(minimum=[normalized(z, unit) for z in low],
                maximum=[normalized(z, unit) for z in high])


def compare(values, format_name, precision, code_bits, exponent):
    limit = (1 << (code_bits - 1)) - 1
    step = 1 << (exponent - UNIT)
    split = bisect_right(values, limit * step // 2)
    end = bisect_right(values, limit * step)
    assert 0 < split < end < len(values)
    all_codes = values[:end]
    witnesses = values[split:end]
    tail_spacing_exponent = exponent + code_bits - precision - 2
    tail_spacing = 1 << (tail_spacing_exponent - UNIT)
    assert all(value % tail_spacing == 0 for value in witnesses)
    relative_steps = sorted({tail_spacing_exponent - exponent,
                             tail_spacing_exponent + 1 - exponent, -2, 0})
    rows = []
    for shift in relative_steps:
        fine = 1 << (exponent + shift - UNIT)
        marginal = error_extrema(all_codes, fine, step)
        tail = error_extrema(witnesses, fine, step)
        if shift == tail_spacing_exponent - exponent:
            assert tail["minimum"][0] == tail["maximum"][0] == "0"
        if shift == tail_spacing_exponent + 1 - exponent:
            assert tail["minimum"][0] != "0" or tail["maximum"][0] != "0"
        rows.append(dict(relative_step_exponent=shift, cap_extrema=marginal, tail_extrema=tail))
    return dict(source_format=format_name, spectator_code_bits=code_bits,
                coarse_exponent=exponent, cap_encodings=end, witness_encodings=len(witnesses),
                tail_spacing_exponent=tail_spacing_exponent, comparisons=rows)


def run():
    rows = []
    counts = {}
    for format_name, (exp_bits, frac_bits) in FORMATS.items():
        values = list(finite_magnitudes(exp_bits, frac_bits))
        assert values == reference(exp_bits, frac_bits)
        counts[format_name] = len(values)
        for code_bits in (4, 8):
            for exponent in COARSE_EXPONENTS:
                rows.append(compare(values, format_name, frac_bits + 1, code_bits, exponent))
    examples = {}
    for item in rows:
        if item["coarse_exponent"] != 0 or item["spectator_code_bits"] != 8:
            continue
        quarter = next(c for c in item["comparisons"] if c["relative_step_exponent"] == -2)
        source = item["source_format"]
        cap = Fraction(quarter["cap_extrema"]["maximum"][0])
        tail = Fraction(quarter["tail_extrema"]["maximum"][0])
        assert cap == Fraction(1, 8) and tail == (0 if source == "bf16" else Fraction(1, 8))
        examples[source] = dict(cap_only=str(4 * cap), with_group_witness=str(3 * cap + tail))
    return dict(finite_nonnegative_encodings=counts, rows=rows, four_source_unit_dot=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
