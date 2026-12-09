"""Exhaustive rational recurrence and guarded floating-format prefix checks."""

import argparse
from fractions import Fraction
import gzip
from itertools import product
import json
from pathlib import Path

from experiment_evidence import source_provenance
from normalization_separator import rounded
from prefix_tie_mask import admitted

ROOT = Path(__file__).resolve().parents[1]


def nearest_integer(value: Fraction) -> int:
    lower, remainder = divmod(value.numerator, value.denominator)
    twice = 2 * remainder
    return lower + int(twice > value.denominator or
                       (twice == value.denominator and lower % 2 == 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    provenance = source_provenance(ROOT, (Path(__file__).name, "prefix_tie_mask.py",
                                         "normalization_separator.py", "experiment_evidence.py",
                                         "array_evidence_audit.py"))
    destination.mkdir(parents=True, exist_ok=False)
    records, accepted, naive_differences = [], 0, 0
    for initial in range(8, 16):
        for numerators in product(range(-4, 5), repeat=4):
            ratios = [Fraction(value, 4) for value in numerators]
            result = admitted(initial, ratios, precision=4)
            state, exact_prefixes = initial, []
            for ratio in ratios:
                state = nearest_integer(Fraction(state) + ratio)
                exact_prefixes.append(state)
            assert exact_prefixes == result["prefix_codes"]
            physical, physical_prefixes = Fraction(initial, 8), []
            for ratio in ratios:
                physical = rounded(physical + ratio / 8, 4, "nearest_even")
                physical_prefixes.append(str(physical))
            if result["accepted"]:
                assert [str(Fraction(value, 8)) for value in exact_prefixes] == physical_prefixes
                accepted += 1
            naive = initial + sum(map(nearest_integer, ratios))
            naive_differences += result["accepted"] and naive != exact_prefixes[-1]
            records.append({"initial_code": initial, "quarter_unit_terms": numerators,
                            **result, "physical_prefixes": physical_prefixes,
                            "naive_final_code": naive})
    answer = {"status": "complete", **provenance, "cases": len(records),
              "accepted": accepted, "naive_differences_on_accepted": naive_differences,
              "records": records,
              "scope": "Exact rational fixed-grid and p4 format checks; no timing or NPU claim."}
    with (destination / "report.json.gz").open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
            stream.write((json.dumps(answer) + "\n").encode())
    print(json.dumps({key: value for key, value in answer.items() if key not in ("records", "source_sha256")}))


if __name__ == "__main__":
    main()
