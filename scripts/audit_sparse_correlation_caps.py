"""Independent integer cross-multiplication replay of every saved row ratio.

No producer/core imports, matrix products, parameter access or randomness.
The upstream audited row tables define the form; no new forward claim follows.
"""

import argparse
from hashlib import sha256
import io
import json
from math import gcd
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PARENT_SHA = "667bca03c7555d5abd05270a0b9fbef29a7d76cd1deab134a101059048be08ba"


def canonical(numerator, denominator):
    assert denominator > 0
    divisor = gcd(abs(numerator), denominator)
    numerator, denominator = numerator // divisor, denominator // divisor
    return str(numerator) if denominator == 1 else f"{numerator}/{denominator}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    raw_report = (args.directory / "report.json").read_bytes()
    report = json.loads(raw_report)
    assert report["status"] == "complete" and report["parent_sha256"] == PARENT_SHA
    assert report["energy_or_admission_or_final_network_gain_validated"] is False
    assert report["observer_class"] == "Selected exact coefficients plus Gershgorin completion only"
    assert report["display_degrees"] == [1, 2, 4, 8, 16, 32, 64]
    for name, digest in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    folder = ROOT / "reports/statistics/2026-12-12-sparse-correlation-screen"
    raw = (folder / "evidence.zip").read_bytes()
    manifest = json.loads((folder / "manifest.json").read_text())
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"] == PARENT_SHA
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        assert all(sha256(archive.read(k)).hexdigest() == v for k, v in manifest["members"].items())
        parent = json.loads(archive.read("report.json"))
        parent_audit = json.loads(archive.read("audit.json"))
    assert parent_audit["status"] == "passed" and parent["status"] == "complete"
    assert len(parent["forms"]) == len(report["forms"]) == report["distinct_forms"] == 10
    assert len(parent["cases"]) == report["case_aliases"] == 20
    assert parent["cases"] == report["cases"]
    ratio_count, decision_count = 0, 0
    for old, new in zip(parent["forms"], report["forms"], strict=True):
        assert new["dimension"] == old["dimension"] == 128
        for key in ("index", "raw_gram_sha256", "unit"):
            assert new[key] == old[key]
        diagonal = list(map(int, old["diagonal"]))
        total = list(map(int, old["offdiagonal_absolute_sums"]))
        prefixes = [list(map(int, row)) for row in old["top_edge_prefixes"]]
        assert len(diagonal) == len(total) == len(prefixes) == 128
        expected_rows, denominators = [], []
        for i in range(128):
            prefix = prefixes[i]
            assert len(prefix) == 128 and prefix[0] == 0 and prefix[-1] == total[i]
            differences = [prefix[j + 1] - prefix[j] for j in range(127)]
            assert all(x >= 0 for x in differences)
            assert all(a >= b for a, b in zip(differences, differences[1:]))
            denominator = diagonal[i] + total[i]
            assert denominator >= 0 and (denominator != 0 or total[i] == 0)
            denominators.append(denominator)
            expected_rows.append([canonical(2 * value, denominator) if denominator else "0"
                                  for value in prefix])
        assert new["baseline_diagonal"] == list(map(str, denominators))
        assert new["row_ratios"] == expected_rows
        assert len(new["raw_caps"]) == len(new["squared_improvement_caps"]) == len(new["remaining_factors"]) == 128
        maxima = []
        for degree in range(128):
            numerator, denominator = 0, 1
            for i in range(128):
                candidate_n = 2 * prefixes[i][degree]
                candidate_d = denominators[i] or 1
                if candidate_n * denominator > numerator * candidate_d:
                    numerator, denominator = candidate_n, candidate_d
            assert new["raw_caps"][degree] == canonical(numerator, denominator)
            bounded_n = min(numerator, denominator)
            assert new["squared_improvement_caps"][degree] == canonical(bounded_n, denominator)
            assert new["remaining_factors"][degree] == canonical(denominator - bounded_n, denominator)
            maxima.append((bounded_n, denominator))
            decision_count += 1
        for entry, degree in zip(new["menu"], report["display_degrees"], strict=True):
            numerator, denominator = maxima[degree]
            remaining = denominator - numerator
            assert entry == dict(degree=degree, maximum_scalar_pair_products=64 * degree,
                                 cap=canonical(numerator, denominator), cap_approx=numerator / denominator,
                                 remaining=canonical(remaining, denominator),
                                 admission_band_multiplier=canonical(denominator, remaining) if remaining else None,
                                 band_multiplier_approx=denominator / remaining if remaining else None)
        ratio_count += 128 * 128
    assert ratio_count == report["exact_row_ratios"] == 163840
    assert decision_count == report["degree_decisions"] == 1280
    audit = dict(status="passed", forms=10, case_aliases=20, degree_decisions=decision_count,
                 exact_row_ratios=ratio_count, parent_sha256=PARENT_SHA,
                 report_sha256=sha256(raw_report).hexdigest(),
                 auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                 scope="Squared-bound ceilings on stored adjoint forms only; no admission or energy gain")
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
