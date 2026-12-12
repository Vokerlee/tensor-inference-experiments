"""Read exact existing row tables; no new Gram, parameters, neural calls or draws.

These are stored output Grams / adjoint-domain forms, not original forward
quantization tests. Ceilings concern squared bounds, not acceptance or energy.
"""

import argparse
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

from experiment_evidence import save_report, source_provenance
from sparse_correlation_caps import relative_caps


ROOT = Path(__file__).resolve().parents[1]
PARENT = "2026-12-12-sparse-correlation-screen"
PARENT_SHA = "667bca03c7555d5abd05270a0b9fbef29a7d76cd1deab134a101059048be08ba"
MENU = (1, 2, 4, 8, 16, 32, 64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", scope=__doc__,
                  **source_provenance(ROOT, (Path(__file__).name, "sparse_correlation_caps.py",
                                            "experiment_evidence.py", "array_evidence_audit.py")),
                  parent=PARENT, parent_sha256=PARENT_SHA, forms=[], display_degrees=list(MENU),
                  energy_or_admission_or_final_network_gain_validated=False,
                  observer_class="Selected exact coefficients plus Gershgorin completion only")
    save_report(args.output / "report.json", report)
    folder = ROOT / "reports/statistics" / PARENT
    manifest = json.loads((folder / "manifest.json").read_text())
    raw = (folder / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"] == PARENT_SHA
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        assert all(sha256(archive.read(k)).hexdigest() == v for k, v in manifest["members"].items())
        parent = json.loads(archive.read("report.json"))
        audit = json.loads(archive.read("audit.json"))
    assert audit["status"] == "passed" and parent["status"] == "complete"
    assert len(parent["forms"]) == 10 and len(parent["cases"]) == 20
    report["cases"] = parent["cases"]
    for form in parent["forms"]:
        result = relative_caps(list(map(int, form["diagonal"])),
                               list(map(int, form["offdiagonal_absolute_sums"])),
                               [list(map(int, row)) for row in form["top_edge_prefixes"]])
        menu = []
        for degree in MENU:
            cap = Fraction(result["squared_improvement_caps"][degree])
            remaining = 1 - cap
            menu.append(dict(degree=degree, maximum_scalar_pair_products=128 * degree // 2,
                             cap=str(cap), cap_approx=float(cap), remaining=str(remaining),
                             admission_band_multiplier=str(1 / remaining) if remaining else None,
                             band_multiplier_approx=float(1 / remaining) if remaining else None))
        report["forms"].append(dict(index=form["index"], raw_gram_sha256=form["raw_gram_sha256"],
                                    unit=form["unit"], menu=menu, **result))
    report.update(status="complete", distinct_forms=10, case_aliases=20,
                  degree_decisions=1280, exact_row_ratios=163840)
    save_report(args.output / "report.json", report)
    print(json.dumps({"menu": [form["menu"] for form in report["forms"]]}), flush=True)


if __name__ == "__main__":
    main()
