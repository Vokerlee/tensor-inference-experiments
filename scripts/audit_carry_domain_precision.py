"""Independently audit precision ceilings with complete small reachable-sum sets."""

import argparse
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path


def significand_width(integer: int) -> int:
    trailing_zeros = (integer & -integer).bit_length() - 1
    return integer.bit_length() - trailing_zeros


def host_round(value: float, precision: int, mode: str) -> float:
    """All audited intermediates have fewer than 53 bits, so host sums are exact."""
    assert value > 0 and math.isfinite(value)
    quantum = math.ldexp(1.0, math.frexp(value)[1] - precision)
    operation = {"toward_zero": math.floor, "down": math.floor,
                 "up": math.ceil, "nearest_even": round}[mode]
    return operation(value / quantum) * quantum


def reachable_sum_evidence(fraction_bits: int) -> list[dict]:
    """Enumerate both signs and raw product exponent sums -2, -1 and zero."""
    lattice = 1 << fraction_bits
    scale = 4 * lattice**2
    terms = {0}
    for a in range(lattice, 2 * lattice):
        for b in range(lattice, 2 * lattice):
            for shift in range(3):
                terms.update((a * b * (1 << shift), -a * b * (1 << shift)))
    offset = max(terms)
    shifts = sorted(term + offset for term in terms)
    bad_shifts = sorted(term + offset for term in terms if term <= 2 * scale)
    reachable, has_bad = 1, 0
    records = []
    for k in range(1, 33):
        previous, previous_bad = reachable, has_bad
        reachable, has_bad = 0, 0
        for shift in shifts:
            reachable |= previous << shift
            has_bad |= previous_bad << shift
        for shift in bad_shifts:
            has_bad |= previous << shift
        if k not in (2, 4, 8, 16, 32):
            continue
        first = (4 * k - 2) * scale + 1 + k * offset
        assert has_bad >> first == 0
        remaining = reachable >> first
        values = []
        while remaining:
            bit = remaining & -remaining
            integer = first + bit.bit_length() - 1 - k * offset
            assert integer % 4 == 0
            values.append(integer // 4)
            remaining ^= bit
        records.append({"fraction_bits": fraction_bits, "k": k,
                        "product_terms": len(terms), "sum_grid_denominator": scale,
                        "reachable_sum_offset": k * offset,
                        "all_sum_mask_hex": hex(reachable),
                        "bad_term_sum_mask_hex": hex(has_bad),
                        "carry_integer_subtotals": values,
                        "sharp_precision": max(map(significand_width, values), default=None)})
    return records


def verify_domain_bounds(rows: dict) -> list[dict]:
    coverage = []
    for f in range(1, 5):
        for record in reachable_sum_evidence(f):
            expected = rows[(f, record["k"])]
            assert record["sharp_precision"] == expected["exact_precision"]
            if record["carry_integer_subtotals"]:
                assert expected["attaining_integer_subtotal"] in record["carry_integer_subtotals"]
            coverage.append(record)
    for (f, k), row in rows.items():
        m = k.bit_length() - 1
        expected = None if m >= f else (2 * f + 2 if m == f - 1 else 2 * f + m + 2)
        assert row["exact_precision"] == expected
        if expected is not None:
            witness = row["attaining_integer_subtotal"]
            assert significand_width(witness) == expected
            subtotal = Fraction(witness, (1 << f)**2)
            assert subtotal + Fraction(2) - Fraction(1, 2**23) >= 4 * k
    return coverage


def verify_separators(records: list[dict]) -> tuple[int, int]:
    pair_count, comparisons = 0, 0
    for row in records:
        probe = row["probe"]
        if probe["status"] != "paired_separator":
            continue
        pair_count += 1
        subtotal = Fraction(probe["subtotal"])
        addends = [Fraction(value) for value in probe["addends"]]
        target = [Fraction(value) for value in probe["outputs"]]
        assert all(subtotal + c >= 4 * row["k"] for c in addends)
        for value in [subtotal, *addends]:
            assert Fraction(float(value)) == value
        for c, expected in zip(addends, target, strict=True):
            total = subtotal + c
            assert Fraction(float(subtotal) + float(c)) == total
            assert Fraction(host_round(float(total), 24, "toward_zero")) == expected
        for alternative in probe["alternatives"]:
            intermediate = host_round(float(subtotal), alternative["precision"],
                                      alternative["intermediate_mode"])
            got = []
            for c in addends:
                assert Fraction(intermediate + float(c)) == Fraction(intermediate) + c
                got.append(Fraction(host_round(intermediate + float(c), 24,
                                               alternative["final_mode"])))
            assert got == [Fraction(value) for value in alternative["outputs"]]
            assert got[0] == got[1] and got != target
            comparisons += 1
    return pair_count, comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report_bytes = args.report.read_bytes()
    if report_bytes[:2] == b"\x1f\x8b":
        report_bytes = gzip.decompress(report_bytes)
    report = json.loads(report_bytes)
    assert report["status"] == "complete"
    rows = {(row["fraction_bits"], row["k"]): row for row in report["records"]}
    assert set(rows) == {(f, 1 << m) for f in range(1, 11) for m in range(1, 13)}
    coverage = verify_domain_bounds(rows)
    pairs, comparisons = verify_separators(report["records"])
    result = {"status": "complete", "producer_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
              "audit_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "domains": len(rows), "enumerated_small_domains": len(coverage),
              "small_domains": coverage, "separating_pairs": pairs,
              "rejected_precision_mode_pairs": comparisons}
    with args.output.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
            stream.write((json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps({key: value for key, value in result.items() if key != "small_domains"}))


if __name__ == "__main__":
    main()
