"""Independent literal rational-vector replay of fixed-direction headroom."""

import argparse
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PARENT = "2026-12-12-useful-product-output"
DIGEST = "e41c175d4bda4a23ec3c2faca1ef4fa398048c41c844cdb5f5c26b5a50e750b8"
NAMES = ("raw", "current", "affine", "best1", "projected")


def encoded(value):
    return dict(numerator_hex=hex(value.numerator), denominator_hex=hex(value.denominator))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    raw_report = (args.directory / "report.json").read_bytes()
    report = json.loads(raw_report)
    assert report["status"] == "complete" and report["parent"] == {PARENT: DIGEST}
    assert report["budgets"] == ["1/200", "1/100", "1/50", "1/20"]
    assert report["aggregate_encoding"] == "signed numerator hex / positive denominator hex"
    for name in ("cross_term_uses_offline_reference", "prepared_dual_not_constructed", "exact_correction_and_preparation_are_unpaid"):
        assert report[name] is True
    assert report["native_policy_or_final_network_or_energy_validated"] is False
    for name, digest in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    folder = ROOT / "reports/statistics" / PARENT
    manifest = json.loads((folder / "manifest.json").read_text())
    payload = (folder / "evidence.zip").read_bytes()
    assert sha256(payload).hexdigest() == manifest["capsule_sha256"] == DIGEST
    archive = zipfile.ZipFile(io.BytesIO(payload))
    assert set(archive.namelist()) == set(manifest["members"])
    assert all(sha256(archive.read(k)).hexdigest() == h for k, h in manifest["members"].items())
    parent = json.loads(gzip.decompress(archive.read("report.json.gz")))
    assert parent["status"] == "complete" and len(report["cases"]) == len(parent["cases"]) == 8
    families, count, entries = {}, 0, 0
    for case, old in zip(report["cases"], parent["cases"], strict=True):
        for field in ("index", "family", "shape", "fixed_weight_identity", "source_identity", "selected_rows"):
            assert case[field] == old[field]
        payload = archive.read(old["statistics"])
        assert sha256(payload).hexdigest() == old["statistics_sha256"]
        with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
            reference = arrays["reference"].tolist()
            products = arrays["products"].tolist()
            direction = arrays["constant"].tolist()
        m, k, n = old["shape"]
        assert len(direction) == n and len(reference) == m
        norm = sum(v * v for v in direction)
        unit = F(2) ** (2 * (old["source_unit"] + old["weight_unit"]))
        assert len(case["readouts"]) == len(old["readouts"]) == 3
        for bi, (readout, previous) in enumerate(zip(case["readouts"], old["readouts"], strict=True)):
            assert readout["bits"] == previous["bits"] == [4, 6, 8][bi]
            assert len(readout["rows"]) == len(previous["rows"]) == m
            totals = {name: F() for name in NAMES}
            comparisons = {name: dict(improved=0, harmed=0, tied=0) for name in ("raw", "affine")}
            gates = [dict(budget=b, counts={name: 0 for name in NAMES}) for b in report["budgets"]]
            for i, (saved, old_row) in enumerate(zip(readout["rows"], previous["rows"], strict=True)):
                assert saved["row"] == old_row["row"] == i
                assert len(products[bi][i]) == len(reference[i]) == n
                error = [a - b for a, b in zip(products[bi][i], reference[i], strict=True)]
                cross = sum(a * b for a, b in zip(error, direction, strict=True))
                coefficient = F(cross, norm) if norm else F()
                assert saved["coefficient_integer_source_units"] == str(coefficient)
                assert saved["cross_integer"] == str(cross) and saved["direction_norm_squared_integer"] == str(norm)
                corrected = [F(v) - coefficient * b for v, b in zip(error, direction, strict=True)]
                assert sum(v * b for v, b in zip(corrected, direction, strict=True)) == 0
                actual = sum(v * v for v in corrected) * unit
                raw = sum(v * v for v in error) * unit
                assert actual <= raw == F(old_row["sse"]["raw"])
                expected = {name: old_row["sse"][name] for name in NAMES if name != "projected"}
                expected["projected"] = str(actual)
                assert saved["sse"] == expected
                for name in NAMES:
                    totals[name] += F(expected[name])
                for name in comparisons:
                    comparisons[name]["improved" if actual < F(expected[name]) else "harmed" if actual > F(expected[name]) else "tied"] += 1
                ref_norm = sum(v * v for v in reference[i]) * unit
                assert ref_norm == F(old_row["reference_squared"])
                for gate in gates:
                    threshold = F(gate["budget"]) ** 2 * ref_norm
                    for name in NAMES:
                        gate["counts"][name] += F(expected[name]) <= threshold
                count += 1
                entries += n
            assert readout["totals"] == {name: encoded(value) for name, value in totals.items()}
            assert readout["comparisons"] == comparisons and readout["gates"] == gates
            family = families.setdefault(old["family"], {}).setdefault(str(readout["bits"]), {name: F() for name in NAMES})
            for name in NAMES:
                family[name] += totals[name]
    assert count == report["row_bit_cases"] == 1056
    assert report["families"] == {f: {b: {name: encoded(v) for name, v in values.items()} for b, values in entries.items()} for f, entries in families.items()}
    assert report["descriptive_sse_over_raw"] == {f: {b: {name: float(v / values["raw"]) if values["raw"] else None
                                                       for name, v in values.items()} for b, values in entries.items()} for f, entries in families.items()}
    audit = dict(status="passed", row_bit_cases=count, rational_corrected_entries=entries,
                 report_sha256=sha256(raw_report).hexdigest(), auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)
    archive.close()


if __name__ == "__main__":
    main()
