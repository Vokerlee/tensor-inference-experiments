"""Exhaustive single-query coverage for one fixed positive normalization probe.

Every binary32 C in [1,2) is tested with exact integer grid arithmetic. This
validates one domain; the positive-addend lower-bound argument has its own
normality/no-overflow and unknown fixed rounding-mode assumptions.
"""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np

from experiment_evidence import source_provenance
from normalization_separator import generate_cases

ROOT = Path(__file__).resolve().parents[1]


def coverage():
    case = next(row for row in generate_cases() if row["k"] == 8)
    ticks = 1 << 23
    subtotal = Fraction(case["subtotal"]) * ticks
    assert subtotal.denominator == 1
    subtotal = int(subtotal)
    # S is in [16,32), hence FP32 spacing is 16 ticks; S+C is in
    # [32,64), with 32-tick spacing. C itself is an exact integer tick count.
    assert 16 * ticks <= subtotal < 32 * ticks
    assert 32 * ticks < subtotal + ticks and subtotal + 2 * ticks < 64 * ticks
    below = subtotal // 16 * 16
    above = below + 16
    width = 1 << 16
    low_masks, high_masks = [], []
    totals = dict(c_values=ticks, below_matches=0, above_matches=0, both_match=0, neither_matches=0)
    for start in range(ticks, 2 * ticks, width):
        c = np.arange(start, start + width, dtype=np.int64)
        reference = (subtotal + c) // 32
        low = (below + c) // 32 == reference
        high = (above + c) // 32 == reference
        assert np.all(low | high)
        low_masks.append(np.packbits(low, bitorder="little"))
        high_masks.append(np.packbits(high, bitorder="little"))
        totals["below_matches"] += int(low.sum())
        totals["above_matches"] += int(high.sum())
        totals["both_match"] += int((low & high).sum())
        totals["neither_matches"] += int((~low & ~high).sum())
    selected = []
    for value in case["c"]:
        c = Fraction(value) * ticks
        assert c.denominator == 1
        c = int(c)
        reference = (subtotal + c) // 32
        selected.append(dict(c_ticks=c, reference=reference,
                             below=(below + c) // 32, above=(above + c) // 32))
    assert selected[0]["reference"] != selected[1]["reference"]
    assert selected[0]["below"] == selected[1]["below"]
    assert selected[0]["above"] == selected[1]["above"]
    assert totals["neither_matches"] == 0
    arrays = dict(below_matches=np.concatenate(low_masks), above_matches=np.concatenate(high_masks))
    return arrays, dict(totals=totals, subtotal_ticks=subtotal, grid_denominator=ticks,
                        c_range_ticks=[ticks, 2 * ticks], reference_spacing_ticks=32,
                        intermediate_spacing_ticks=16, pair=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    provenance = source_provenance(ROOT, (Path(__file__).name, "normalization_separator.py",
                                           "experiment_evidence.py", "array_evidence_audit.py"))
    arrays, summary = coverage()
    path = output / "arrays.npz"
    np.savez_compressed(path, **arrays)
    report = dict(status="complete", **provenance, **summary, arrays=path.name,
                  arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  scope="All positive FP32 C in [1,2) for the fixed S; no arbitrary stateful/device identifiability claim.")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(status="complete", **summary)))


if __name__ == "__main__":
    main()
