"""Ideal fixed W1 output-direction headroom on existing exact products only.

The cross term uses an OFFLINE reference. A runtime equivalent needs prepared
W^T b metadata; it is not constructed here or supplied for free by a cache.
"""

import argparse
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from experiment_evidence import save_report, source_provenance
from prepared_output_projection import project
from useful_product_output import aggregate_record


ROOT = Path(__file__).resolve().parents[1]
PARENT = "2026-12-12-useful-product-output"
DIGEST = "e41c175d4bda4a23ec3c2faca1ef4fa398048c41c844cdb5f5c26b5a50e750b8"
NAMES = ("raw", "current", "affine", "best1", "projected")
BUDGETS = (F(1, 200), F(1, 100), F(1, 50), F(1, 20))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", scope=__doc__,
                  **source_provenance(ROOT, (Path(__file__).name, "prepared_output_projection.py",
                                            "useful_product_output.py", "experiment_evidence.py", "array_evidence_audit.py")),
                  parent={PARENT: DIGEST}, cases=[], budgets=list(map(str, BUDGETS)),
                  cross_term_uses_offline_reference=True, prepared_dual_not_constructed=True,
                  exact_correction_and_preparation_are_unpaid=True,
                  native_policy_or_final_network_or_energy_validated=False)
    save_report(args.output / "report.json", report)
    folder = ROOT / "reports/statistics" / PARENT
    manifest = json.loads((folder / "manifest.json").read_text())
    payload = (folder / "evidence.zip").read_bytes()
    assert sha256(payload).hexdigest() == manifest["capsule_sha256"] == DIGEST
    archive = zipfile.ZipFile(io.BytesIO(payload))
    assert set(archive.namelist()) == set(manifest["members"])
    assert all(sha256(archive.read(k)).hexdigest() == h for k, h in manifest["members"].items())
    parent = json.loads(gzip.decompress(archive.read("report.json.gz")))
    assert parent["status"] == "complete" and len(parent["cases"]) == 8
    families, count = {}, 0
    for old in parent["cases"]:
        raw = archive.read(old["statistics"])
        assert sha256(raw).hexdigest() == old["statistics_sha256"]
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            reference, products, direction = [arrays[name].copy() for name in ("reference", "products", "constant")]
        m, k, n = old["shape"]
        assert reference.shape == (m, n) and products.shape == (3, m, n) and direction.shape == (n,)
        scale = F(2) ** (2 * (old["source_unit"] + old["weight_unit"]))
        case = {name: old[name] for name in ("index", "family", "shape", "fixed_weight_identity", "source_identity", "selected_rows")}
        case["readouts"] = []
        for bi, old_readout in enumerate(old["readouts"]):
            totals = {name: F() for name in NAMES}
            comparisons = {name: dict(improved=0, harmed=0, tied=0) for name in ("raw", "affine")}
            gates = [dict(budget=str(eps), counts={name: 0 for name in NAMES}) for eps in BUDGETS]
            rows = []
            for i, old_row in enumerate(old_readout["rows"]):
                error = [int(a) - int(b) for a, b in zip(products[bi, i], reference[i], strict=True)]
                coefficient, raw_energy, projected, cross, norm = project(error, direction)
                values = {name: F(old_row["sse"][name]) for name in NAMES if name != "projected"}
                assert raw_energy * scale == values["raw"]
                values["projected"] = projected * scale
                for name, value in values.items():
                    totals[name] += value
                for name in comparisons:
                    comparisons[name]["improved" if values["projected"] < values[name] else "harmed" if values["projected"] > values[name] else "tied"] += 1
                ref_norm = F(old_row["reference_squared"])
                for eps, gate in zip(BUDGETS, gates, strict=True):
                    for name, value in values.items():
                        gate["counts"][name] += value <= eps * eps * ref_norm
                rows.append(dict(row=i, coefficient_integer_source_units=str(coefficient), cross_integer=str(cross),
                                 direction_norm_squared_integer=str(norm), sse={name: str(v) for name, v in values.items()}))
                count += 1
            case["readouts"].append(dict(bits=old_readout["bits"], comparisons=comparisons, gates=gates,
                                         totals={name: aggregate_record(value) for name, value in totals.items()}, rows=rows))
            family = families.setdefault(old["family"], {}).setdefault(str(old_readout["bits"]), {name: F() for name in NAMES})
            for name in NAMES:
                family[name] += totals[name]
        report["cases"].append(case)
        save_report(args.output / "report.json", report)
    assert count == 1056
    report.update(status="complete", row_bit_cases=count,
                  aggregate_encoding="signed numerator hex / positive denominator hex",
                  families={f: {b: {name: aggregate_record(v) for name, v in values.items()} for b, values in entries.items()}
                            for f, entries in families.items()},
                  descriptive_sse_over_raw={f: {b: {name: float(v / values["raw"]) if values["raw"] else None
                                                   for name, v in values.items()} for b, values in entries.items()}
                                           for f, entries in families.items()})
    save_report(args.output / "report.json", report)
    print(json.dumps(dict(descriptive_sse_over_raw=report["descriptive_sse_over_raw"])), flush=True)
    archive.close()


if __name__ == "__main__":
    main()
