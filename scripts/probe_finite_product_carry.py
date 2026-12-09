"""Exact finite-significand carry gate; no hardware width or energy inference."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np

from experiment_evidence import source_provenance

ROOT = Path(__file__).resolve().parents[1]
FORMATS = {"e2m1": 2, "e5m2": 3, "e4m3": 4, "bf16": 8, "fp16": 11}


def enumeration(precision):
    lower = 1 << (precision - 1)
    source = np.arange(lower, 2 * lower, dtype=np.int64)
    product = source[:, None] * source[None, :]
    boundary = 2 * lower * lower
    normalized = np.where(product < boundary, 2 * product, product)
    maximum = int(normalized.max())
    pairs = np.argwhere(normalized == maximum)
    factors = tuple(int(source[i]) for i in pairs[0])
    return Fraction(maximum, 2 * lower * lower), factors, len(pairs), normalized.max(axis=1)


def factor_bound(precision):
    """Independent exact predecessor search below normalization boundary."""
    lower = 1 << (precision - 1)
    upper = 2 * lower - 1
    boundary = 2 * lower * lower
    below = max(a * min(upper, (boundary - 1) // a) for a in range(lower, upper + 1))
    # Above-boundary normalization divides by two; maximum is at both maxima.
    return max(Fraction(below, lower * lower), Fraction(upper * upper, 2 * lower * lower))


def extra_bits(products, product_peak, *, guard=0):
    precision = 24 + guard
    unit = 1 << (precision - 1)
    peak = product_peak * unit
    assert peak.denominator == 1
    accumulator = ((1 << 24) - 1) << guard
    maximum = products * int(peak) + accumulator
    return maximum.bit_length() - precision, maximum, int(peak), accumulator


def wrapped_sum(values, precision, extra):
    integers = [value * (1 << (precision - 1)) for value in values]
    assert all(value.denominator == 1 for value in integers)
    magnitude = sum(int(value) for value in integers) % (1 << (precision + extra))
    return Fraction(magnitude, 1 << (precision - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output_directory = args.output.resolve()
    output_directory.relative_to(ROOT / "results")
    output_directory.mkdir(parents=True, exist_ok=False)
    destination = output_directory / "report.json"
    report = dict(status="running", **source_provenance(ROOT, (Path(__file__).name,
                  "experiment_evidence.py", "array_evidence_audit.py")),
                  formats={}, constructive_witnesses=[], limits=[
                      "Normalized exact products, one fixed common exponent and separate magnitude/sign.",
                      "No statement about physical tensor-core width, arbitrary models or energy.",
                      "Early normalization is an observational alternative to a wide accumulator."])
    arrays = {}
    for name, precision in FORMATS.items():
        peak, pair, multiplicity, row_maxima = enumeration(precision)
        assert peak == factor_bound(precision)
        lower = 1 << (precision - 1)
        factor_product = Fraction(pair[0] * pair[1], lower * lower)
        normalized_product = factor_product / (2 if factor_product >= 2 else 1)
        assert normalized_product == peak
        data = np.array([extra_bits(k, peak, guard=guard)[0]
                         for guard in (0, 1) for k in range(1, 1025)], dtype=np.int16).reshape(2, 1024)
        arrays[name + "_extra_bits"] = data
        arrays[name + "_row_maxima"] = row_maxima
        records = {}
        for k in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
            records[str(k)] = {}
            for guard in (0, 1):
                required, maximum, product, accumulator = extra_bits(k, peak, guard=guard)
                width = 24 + guard + required
                assert maximum < (1 << width) and maximum >= (1 << (width - 1))
                records[str(k)][str(guard)] = dict(extra_bits=required, maximum_integer=maximum,
                                                   product_integer=product, accumulator_integer=accumulator)
        report["formats"][name] = dict(input_significand_bits=precision, normalized_product_peak=str(peak),
                                        attaining_factor_integers=pair, factor_denominator=lower,
                                        maximum_pair_multiplicity=multiplicity, selected_k=records)
    for products, value, too_small in ((4, Fraction(7, 4), 2), (8, Fraction(15, 8), 3)):
        expected = (products + 1) * value
        for guard in (0, 1):
            p = 24 + guard
            terms = [value] * (products + 1)
            narrow = wrapped_sum(terms, p, too_small)
            wide = wrapped_sum(terms, p, too_small + 1)
            assert narrow != expected and wide == expected
            assert wrapped_sum([value] * products, p, too_small) == products * value
            report["constructive_witnesses"].append(dict(products=products, guard=guard, value=str(value),
                                                          expected=str(expected), narrow=str(narrow), wide=str(wide)))
    # These signatures are also achievable by an early-normalizing IEEE sum:
    # products and every partial here are exactly representable. It is not a
    # valid physical-width identification test without the fixed-exponent model.
    for name in ("e4m3", "e5m2"):
        assert report["formats"][name]["selected_k"]["256"]["0"]["extra_bits"] == 8
        assert report["formats"][name]["selected_k"]["256"]["1"]["extra_bits"] == 8
    assert report["formats"]["bf16"]["selected_k"]["128"]["0"]["extra_bits"] == 8
    output = output_directory / "arrays.npz"
    np.savez_compressed(output, **arrays)
    report.update(status="complete", arrays=output.name,
                  arrays_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    destination.write_text(json.dumps(report, indent=2) + "\n")
    for name, row in report["formats"].items():
        print(json.dumps(dict(format=name, peak=row["normalized_product_peak"],
                              k128=row["selected_k"]["128"]["0"]["extra_bits"],
                              k256=row["selected_k"]["256"]["0"]["extra_bits"])))
    print(json.dumps(dict(status="complete", witnesses=report["constructive_witnesses"])))


if __name__ == "__main__":
    main()
