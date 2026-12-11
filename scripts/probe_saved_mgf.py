"""Prespecified exponential-law screen on existing finite-rounding statistics.

This changes the concentration family and imposes a conditional joint MGF
law; it is not another credit-only refinement or a demonstrated RNG circuit.
No neural execution, raw product, new quantization or target timing occurs.
"""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

import numpy as np

from bernoulli_mgf import (
    DENOMINATOR, METHODS, cohort_profile, grouped_proxies, law_table,
    radius_squared, receiver_profile,
)
from experiment_evidence import source_provenance
from saved_headroom_data import Capsule, MOMENTS, RECEIVERS, ROOT, joined_cases
from saved_headroom_metrics import moment_metrics, within_budgets


GAMMAS = ("gershgorin", "spectral_numerical")
BIASES = ("bias_cap_squared", "measured_bias_squared", "output_bias_squared")


def previous_result():
    folder = ROOT / "reports/statistics/2026-12-11-saved-headroom"
    manifest = json.loads((folder / "manifest.json").read_text())
    raw = (folder / "evidence.zip").read_bytes()
    if sha256(raw).hexdigest() != manifest["capsule_sha256"]:
        raise ValueError("The previous headroom capsule changed")
    with zipfile.ZipFile(folder / "evidence.zip") as archive:
        report = archive.read("report.json")
    if sha256(report).hexdigest() != manifest["report_sha256"]:
        raise ValueError("The previous headroom report changed")
    return json.loads(report), manifest["report_sha256"]


def evaluate(case, configurations, budgets):
    reference = case.receiver["reference_squared"]
    source = grouped_proxies(case.moments, case.group_sizes)
    profiles = {gamma: {method: receiver_profile(fields, case.moment_record["gamma_" + gamma])
                        for method, fields in source.items()} for gamma in GAMMAS}
    bias = {gamma: moment_metrics(case.moments, case.moment_record["gamma_" + gamma], case.group_sizes)
            for gamma in GAMMAS}
    arrays = {}
    rows, cohorts = [], []
    for config in configurations:
        gamma, method = config["gamma"], config["method"]
        fields = profiles[gamma][method]
        squared_bias = bias[gamma][config["bias"]]
        rows.append(within_budgets(radius_squared(fields, squared_bias, config["alpha"]), reference, budgets))
        cohorts.append(within_budgets(radius_squared(
            cohort_profile(fields), squared_bias.sum(axis=-1), config["alpha"]
        ), reference.sum(), budgets))
    arrays["mgf_rows"], arrays["mgf_cohorts"] = np.stack(rows), np.stack(cohorts)
    energies = (case.receiver["actual_error_squared"], bias["gershgorin"]["conditional_mse"])
    arrays["baseline_rows"] = np.stack([within_budgets(value, reference, budgets) for value in energies])
    arrays["baseline_cohorts"] = np.stack([
        within_budgets(value.sum(axis=-1), reference.sum(), budgets) for value in energies
    ])
    for gamma, methods in profiles.items():
        for method, values in methods.items():
            for name, value in values.items():
                arrays[f"{gamma}_{method}_{name}"] = value
    for curve in case.receiver_record["curves"]:
        index = budgets.index(curve["relative_budget"])
        if arrays["baseline_rows"][0, index].sum(axis=-1).tolist() != curve["actual_feasible_rows"]:
            raise ValueError("The original RNE row control changed")
    for curve in case.moment_record["curves"]:
        index = budgets.index(curve["relative_budget"])
        if arrays["baseline_cohorts"][0, index].tolist() != curve["rne_cohort_feasible"]:
            raise ValueError("The original RNE cohort control changed")
        if arrays["baseline_cohorts"][1, index].tolist() != curve["sr_mean_cohort_feasible"]:
            raise ValueError("The original conditional-MSE control changed")
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.resolve().relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    names = (Path(__file__).name, "bernoulli_mgf.py", "saved_headroom_data.py",
             "saved_headroom_metrics.py", "experiment_evidence.py", "array_evidence_audit.py")
    provenance = source_provenance(ROOT, names)
    source_folder = output / "executed-source"
    source_folder.mkdir()
    for name in names:
        (source_folder / name).write_bytes((ROOT / "scripts" / name).read_bytes())
    previous, previous_hash = previous_result()
    with Capsule(MOMENTS) as moments, Capsule(RECEIVERS) as receivers:
        if moments.report["probability_denominator"] != DENOMINATOR:
            raise ValueError("The original finite probability denominator changed")
        budgets, risks = moments.report["relative_budgets"], moments.report["risks"]
        if budgets != [0.005, 0.01, 0.02, 0.05] or risks != [0.05, 0.01, 0.001]:
            raise ValueError("The original prespecified grid changed")
        configurations = [dict(gamma=gamma, method=method, bias=bias, alpha=alpha)
                          for gamma, method, bias, alpha in product(GAMMAS, METHODS, BIASES, risks)]
        variance, proxy, hull = law_table()
        report = {
            "status": "running", **provenance, "scope": __doc__,
            "bits": [4, 6, 8], "relative_budgets": budgets, "risks": risks,
            "configurations": configurations, "baseline_methods": ["rne_actual", "conditional_mse"],
            "probability_denominator": DENOMINATOR,
            "law_table": {"variance": variance.tolist(), "proxy": proxy.tolist(), "upper_hull": hull.tolist()},
            "joint_mgf_contract": "conditional independent Bernoulli coordinates and independent matrix-row draws",
            "four_wise_independence_sufficient": False,
            "rng_implementation_validated": False, "coefficients_finitely_certified": False,
            "threshold_slack": 0, "whole_network_or_energy_guarantee": False,
            "input_capsules": {"moments": moments.manifest["capsule_sha256"],
                               "receivers": receivers.manifest["capsule_sha256"]},
            "previous_headroom_report_sha256": previous_hash,
            "previous_headroom_configurations": previous["moment_configurations"],
            "previous_headroom_families": previous["families"],
            "cases": [], "families": {},
        }
        for case in joined_cases(moments, receivers):
            arrays = evaluate(case, configurations, budgets)
            path = output / f"case{case.index:03d}.npz"
            np.savez_compressed(path, **arrays)
            family = case.moment_record["network"]
            record = {
                "index": case.index, "network": family,
                "matrix_shape": case.moment_record["selected_matrix_shape"],
                "valid_group_sizes": case.group_sizes.tolist(),
                "moment_statistics_sha256": case.moment_record["statistics_sha256"],
                "receiver_statistics_sha256": case.receiver_record["statistics_sha256"],
                "statistics": path.name, "statistics_sha256": sha256(path.read_bytes()).hexdigest(),
            }
            report["cases"].append(record)
            if family not in report["families"]:
                report["families"][family] = {
                    "cases": 0, "rows": 0,
                    **{name: np.zeros(value.shape[:-1] if name.endswith("rows") else value.shape,
                                      dtype=np.int64)
                       for name, value in arrays.items() if name.endswith(("rows", "cohorts"))},
                }
            totals = report["families"][family]
            totals["cases"] += 1
            totals["rows"] += record["matrix_shape"][0]
            for name in ("mgf_rows", "mgf_cohorts", "baseline_rows", "baseline_cohorts"):
                totals[name] += arrays[name].sum(axis=-1) if name.endswith("rows") else arrays[name]
            print(json.dumps({"case": case.index, "status": "complete"}), flush=True)
        for fields in report["families"].values():
            for name, value in fields.items():
                if isinstance(value, np.ndarray):
                    fields[name] = value.tolist()
        report["status"] = "complete"
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "complete", "cases": len(report["cases"]),
                      "rows": sum(value["rows"] for value in report["families"].values())}))


if __name__ == "__main__":
    main()
