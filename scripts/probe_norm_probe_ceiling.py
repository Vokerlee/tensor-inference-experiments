"""Price finite norm witnesses and ideal selective acquisition from saved data.

No network, weights, candidate draws or new receiving products are used.
Per-case source/reference norms remain offline opportunity information. The
full fixed integer count range 1..127 is retained, not an endpoint shortcut.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from experiment_evidence import source_provenance, save_report
from norm_probe_ceiling import (
    CALIBRATIONS, LAYOUTS, PRICES, PROBE_COUNTS, PROBE_RISKS,
    admission_ceiling, calibration, cost_lower, prefix_prices, slots_for,
)


ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "reports/statistics/2026-12-11-full-output-opportunity"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, "norm_probe_ceiling.py",
                                         "experiment_evidence.py", "array_evidence_audit.py"))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((SAVED / "manifest.json").read_text())
    raw = (SAVED / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"]
    archive = zipfile.ZipFile(io.BytesIO(raw))
    assert set(archive.namelist()) == set(manifest["members"])
    assert all(sha256(archive.read(n)).hexdigest() == h for n,h in manifest["members"].items())
    source = json.loads(archive.read("report.json"))
    assert source["status"] == "complete" and len(source["cases"]) == 8
    assert json.loads(archive.read("audit.json"))["status"] == "passed"
    configs, budgets = source["configurations"], source["relative_budgets"]
    alphas = [c["alpha"] for c in configs]
    table = np.array([[[calibration(s,d,m) for s in PROBE_COUNTS] for d in PROBE_RISKS]
                      for m in CALIBRATIONS])
    report = dict(status="running", scope=__doc__, **provenance, cases=[], families={},
                  input_capsule_sha256=manifest["capsule_sha256"], input_report_sha256=manifest["report_sha256"],
                  configurations=configs, relative_budgets=budgets, bits=source["bits"],
                  calibrations=CALIBRATIONS, calibration_constants=table.tolist(),
                  probe_counts=PROBE_COUNTS, probe_risks=PROBE_RISKS, layouts=LAYOUTS, pair_prices=PRICES,
                  source_and_probe_risks_are_separate=True, summary=[],
                  total_served_failure_bound="source alpha + probe delta under declared contracts",
                  current_probe_bank_independent_of_candidate_required=True,
                  actual_probe_law_sampled=False, metadata_or_kernel_finitely_certified=False,
                  output_scope="Complete logical cohort; row-wise mixed-mode hardware not assumed")
    save_report(args.output / "report.json", report)
    aggregates = {}
    for record in source["cases"]:
        data = archive.read(record["statistics"])
        assert sha256(data).hexdigest() == record["statistics_sha256"]
        with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
            radii = arrays["cohort_radii_squared"].copy()
            reference = float(arrays["reference_squared"].sum())
        upper = np.empty((2, 3, 127, 72, 4, 3))
        for m, method in enumerate(CALIBRATIONS):
            for d, delta in enumerate(PROBE_RISKS):
                for s, count in enumerate(PROBE_COUNTS):
                    upper[m,d,s] = admission_ceiling(radii, reference, budgets, alphas, count, delta, method)
        shape = record["selected_matrix_shape"]
        # Six price/layout families; invalid encoded plans stay +inf for always-probe.
        values = np.full((2,3,*upper.shape), np.inf)
        valid = np.zeros((2,127), dtype=np.bool_)
        for layout, name in enumerate(LAYOUTS):
            for s, count in enumerate(PROBE_COUNTS):
                slots = slots_for(shape[2], count, name)
                if slots >= 128:
                    continue
                valid[layout,s] = True
                for p, price in enumerate(PRICES):
                    accepted, rejected, high = prefix_prices(shape, slots, price)
                    values[layout,p,:,:,s] = cost_lower(upper[:,:,s], accepted, rejected)
        high = shape[0] * ((shape[2]+127)//128) * ((shape[1]+127)//128)
        selected = np.minimum(1, values)
        percase_count = selected.min(axis=4)
        percase_width = percase_count.min(axis=-1)
        filename = f"case{record['index']:02d}.npz"
        np.savez_compressed(args.output / filename, upper_acceptance=upper, valid_plans=valid,
                            selected_count_cost=percase_count, selected_count_width_cost=percase_width)
        primary = next(i for i,c in enumerate(configs) if c == dict(
            gamma="spectral_numerical", bias="bias_cap_squared", alpha=0.001, method="portfolio"))
        curve = values[1,0,1,2,:,primary,3,2]
        count = int(curve.argmin()) + 1
        report["cases"].append(dict(index=record["index"], network=record["network"],
            matrix_shape=shape, high_issues=high, source_statistics_sha256=record["statistics_sha256"],
            primary_example=dict(source_risk=0.001, probe_risk=0.001, budget=0.05,
                gamma="spectral_numerical", bias="bias_cap_squared", method="portfolio",
                bits=8, calibration="optimized_mgf", layout="bounded_signed_byte_planes", paired_price=1.,
                best_probe_count=count, best_probe_slots=slots_for(shape[2],count,LAYOUTS[1]),
                minimum_probe_cost_lower=float(curve.min()),
                selective_cost_lower=float(min(1,curve.min())),
                acceptance_upper_at_count=float(upper[1,2,count-1,primary,3,2])),
            statistics=filename, statistics_sha256=sha256((args.output/filename).read_bytes()).hexdigest()))
        group = aggregates.setdefault(record["network"], dict(high=0, cases=0, geometry=shape[1:],
            always=np.zeros_like(values), selective=np.zeros_like(values),
            percase=np.zeros_like(percase_count), percase_width=np.zeros_like(percase_width)))
        assert group["geometry"] == shape[1:]
        group["high"] += high; group["cases"] += 1
        group["always"] += high * values
        group["selective"] += high * selected
        group["percase"] += high * percase_count
        group["percase_width"] += high * percase_width
        print(json.dumps(dict(case=record["index"], counts=127, valid=valid.sum(axis=1).tolist())),flush=True)
    for name, group in aggregates.items():
        always = group["always"] / group["high"]
        selective = group["selective"] / group["high"]
        filename = name + "-family.npz"
        np.savez_compressed(args.output / filename,
            always_cost_min=always.min(axis=4), always_minimizer_count=always.argmin(axis=4)+1,
            selective_cost_min=selective.min(axis=4), selective_minimizer_count=selective.argmin(axis=4)+1,
            percase_count_cost=group["percase"]/group["high"],
            percase_count_width_cost=group["percase_width"]/group["high"])
        for layout, layout_name in enumerate(LAYOUTS):
            for p, price in enumerate(PRICES):
                for m, method in enumerate(CALIBRATIONS):
                    for d, delta in enumerate(PROBE_RISKS):
                        for gamma in ("gershgorin", "spectral_numerical"):
                            c = next(i for i,v in enumerate(configs) if v == dict(
                                gamma=gamma, bias="bias_cap_squared", alpha=0.001, method="portfolio"))
                            for b, budget in enumerate(budgets):
                                report["summary"].append(dict(network=name, layout=layout_name,
                                    paired_price=price, calibration=method, probe_risk=delta,
                                    source_risk=0.001, gamma=gamma, bias="bias_cap_squared", method="portfolio",
                                    budget=budget, bits=8,
                                    always_lower=float(always[layout,p,m,d,:,c,b,2].min()),
                                    selective_fixed_count_lower=float(selective[layout,p,m,d,:,c,b,2].min()),
                                    selective_percase_count_lower=float(group["percase"][layout,p,m,d,c,b,2]/group["high"]),
                                    selective_percase_count_width_lower=float(group["percase_width"][layout,p,m,d,c,b]/group["high"])))
        report["families"][name] = dict(cases=group["cases"], high_issues=group["high"], geometry=group["geometry"],
            statistics=filename, statistics_sha256=sha256((args.output/filename).read_bytes()).hexdigest())
    archive.close()
    report["status"] = "complete"
    save_report(args.output / "report.json", report)
    print("Complete saved-data probe ceiling: 8 cohorts, 2 calibrations, 127 counts, all source controls",flush=True)


if __name__ == "__main__":
    main()
