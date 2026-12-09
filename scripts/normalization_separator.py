"""Exact parametric separator and all 16 fixed IEEE rounding combinations."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import struct

from experiment_evidence import source_provenance

ROOT = Path(__file__).resolve().parents[1]
MODES = ("nearest_even", "toward_zero", "up", "down")


def binary_exponent(value):
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    return exponent - int(value < Fraction(2) ** exponent)


def rounded(value, precision, mode):
    assert value > 0 and mode in MODES
    unit = Fraction(2) ** (binary_exponent(value) - precision + 1)
    quotient = value / unit
    low = quotient.numerator // quotient.denominator
    residual = quotient - low
    increment = (mode == "up" and residual > 0) or (mode == "nearest_even" and
                 (residual > Fraction(1, 2) or (residual == Fraction(1, 2) and low & 1)))
    return (low + increment) * unit


def generate_cases():
    records = []
    source_maximum = Fraction(2047, 1024)
    for k in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
        subtotal = (k - 1) * source_maximum ** 2 + Fraction(2046, 1024) * source_maximum
        maximum = k * source_maximum ** 2 + Fraction(2) - Fraction(1, 2 ** 23)
        row = dict(k=k, source_fraction_bits=10, subtotal=str(subtotal),
                   maximum_sum=str(maximum), carry_threshold=4 * k)
        if maximum < 4 * k:
            row["status"] = "carry_unreachable_for_all_values_at_this_raw_alignment"
        elif rounded(subtotal, 24, "toward_zero") == subtotal:
            row["status"] = "this_subtotal_already_binary32"
        else:
            h = Fraction(2) ** (binary_exponent(subtotal) - 23)
            rho = subtotal - rounded(subtotal, 24, "toward_zero")
            assert 0 < rho <= h / 2
            target_unit = 2 * h
            minimum = max(subtotal + 1, 4 * k + target_unit)
            target = -((-minimum) // target_unit) * target_unit
            c0 = target - subtotal
            if c0 >= 2:
                row["status"] = "this_constructor_has_insufficient_positive_c_headroom"
            else:
                c1 = c0 - rho / 2
                for c in (c0, c1):
                    assert 1 <= c < 2
                    assert Fraction(struct.unpack("<f", struct.pack("<f", float(c)))[0]) == c
                full = tuple(rounded(subtotal + c, 24, "toward_zero") for c in (c0, c1))
                assert full == (target, target - target_unit)
                alternatives = []
                for intermediate_mode in MODES:
                    intermediate = rounded(subtotal, 24, intermediate_mode)
                    for final_mode in MODES:
                        pair = tuple(rounded(intermediate + c, 24, final_mode) for c in (c0, c1))
                        assert pair[0] == pair[1] and pair != full
                        alternatives.append(dict(intermediate=intermediate_mode, final=final_mode,
                                                 outputs=[str(value) for value in pair]))
                exact_precision = subtotal.numerator.bit_length()
                assert rounded(subtotal, exact_precision, "nearest_even") == subtotal
                alias = [rounded(rounded(subtotal, exact_precision, "nearest_even") + c, 24, "toward_zero")
                         for c in (c0, c1)]
                assert tuple(alias) == full
                row.update(status="paired_separator", c=[str(c0), str(c1)],
                           h=str(h), lost_residual=str(rho), target_outputs=[str(value) for value in full],
                           alternatives=alternatives, exact_intermediate_alias_precision=exact_precision)
        records.append(row)
    assert [row["k"] for row in records if row["status"] == "paired_separator"] == [8, 16, 32, 64, 128, 256]
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    records = generate_cases()
    result = dict(status="complete", records=records,
                  **source_provenance(ROOT, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")),
                  scope="Exact raw-alignment model; native data exist only for K8 on Ada, not the larger fused groups.")
    (directory / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status="complete", statuses={str(row["k"]): row["status"] for row in records},
                          rejected_rounding_model_pairs=96)))


if __name__ == "__main__":
    main()
