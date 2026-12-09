"""Sharp exact-subtotal precision and paired tests on a carry-active domain."""

import argparse
from dataclasses import asdict, dataclass
from fractions import Fraction
import json
from pathlib import Path
import struct

from experiment_evidence import source_provenance
from normalization_separator import MODES, rounded

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CarryDomain:
    fraction_bits: int
    k: int
    maximum_integer_subtotal: int
    minimum_integer_subtotal: int
    headroom: int
    regime: str
    exact_precision: int | None
    attaining_integer_subtotal: int | None


def analyze_domain(fraction_bits: int, k: int) -> CarryDomain:
    """Use a raw exponent maximum of zero and positive FP32 C in [1, 2)."""
    if not 1 <= fraction_bits <= 10 or k < 2 or k & (k - 1):
        raise ValueError("require fraction bits 1..10 and power-of-two K >= 2")
    lattice = 1 << fraction_bits
    maximum_significand = 2 * lattice - 1
    maximum = k * maximum_significand**2
    minimum = (4 * k - 2) * lattice**2 + 1
    headroom = maximum - minimum
    if headroom < 0:
        regime, precision, witness = "unreachable", None, None
    elif headroom < maximum_significand:
        regime = "maximum_products_only"
        precision = (maximum_significand**2).bit_length()
        witness = maximum
    else:
        regime = "full_source_grid_precision"
        precision = 2 * fraction_bits + k.bit_length() + 1
        witness = maximum - maximum_significand
    return CarryDomain(fraction_bits, k, maximum, minimum, headroom,
                       regime, precision, witness)


def paired_test(domain: CarryDomain) -> dict:
    """Exclude all intermediate precisions 24..p*-1 with one fixed pair."""
    if domain.exact_precision is None or domain.exact_precision <= 24:
        return {"status": "no_binary32_precision_to_exclude"}
    lattice = 1 << domain.fraction_bits
    subtotal = Fraction(domain.attaining_integer_subtotal, lattice**2)
    output_spacing = Fraction(2) ** (domain.k.bit_length() - 22)
    minimum = max(subtotal + 1, 4 * domain.k + output_spacing)
    target = -((-minimum) // output_spacing) * output_spacing
    c0 = target - subtotal
    epsilon = Fraction(1, 2 * lattice**2)
    addends = (c0, c0 - epsilon)
    for addend in addends:
        assert 1 <= addend < 2
        assert Fraction(struct.unpack("<f", struct.pack("<f", float(addend)))[0]) == addend
    reference = tuple(rounded(subtotal + c, 24, "toward_zero") for c in addends)
    assert reference == (target, target - output_spacing)
    alternatives = []
    for precision in range(24, domain.exact_precision):
        for intermediate_mode in MODES:
            intermediate = rounded(subtotal, precision, intermediate_mode)
            for final_mode in MODES:
                outputs = tuple(rounded(intermediate + c, 24, final_mode) for c in addends)
                assert outputs[0] == outputs[1] and outputs != reference
                alternatives.append({"precision": precision,
                                     "intermediate_mode": intermediate_mode,
                                     "final_mode": final_mode,
                                     "outputs": [str(value) for value in outputs]})
    for mode in MODES:
        assert rounded(subtotal, domain.exact_precision, mode) == subtotal
    return {"status": "paired_separator", "subtotal": str(subtotal),
            "addends": [str(value) for value in addends],
            "outputs": [str(value) for value in reference],
            "final_spacing": str(output_spacing), "alternatives": alternatives,
            "ceiling_alias_precision": domain.exact_precision}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.relative_to(ROOT / "results")
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "normalization_separator.py",
               "experiment_evidence.py", "array_evidence_audit.py"))
    directory.mkdir(parents=True, exist_ok=False)
    records = []
    for fraction_bits in range(1, 11):
        for exponent in range(1, 13):
            domain = analyze_domain(fraction_bits, 1 << exponent)
            records.append({**asdict(domain), "probe": paired_test(domain)})
    report = {"status": "complete", "records": records, **provenance,
              "scope": "Exact raw-alignment carry predicate; no new native hardware or timing evidence."}
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "complete", "domains": len(records),
                      "separating_pairs": sum(row["probe"]["status"] == "paired_separator" for row in records),
                      "rejected_precision_mode_pairs": sum(len(row["probe"].get("alternatives", [])) for row in records)}))


if __name__ == "__main__":
    main()
