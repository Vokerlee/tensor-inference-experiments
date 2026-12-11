"""One fixed saved-data diagnostic: law, bound-family and spectral headroom.

No model execution, new quantization, weight replay or deployed observer is
performed. Recorded exact means/errors/denominators are offline oracles.
"""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from experiment_evidence import source_provenance
from saved_headroom_data import Capsule, MOMENTS, RECEIVERS, ROOT, joined_cases
from saved_headroom_metrics import (
    NUMERIC_RTOL, moment_metrics, radius_squared, spectral_intervals, within_budgets,
)


GAMMAS = ("gershgorin", "spectral_numerical")
BIASES = ("bias_cap_squared", "measured_bias_squared", "output_bias_squared")
VARIANCES = ("old_variance", "trace_variance", "credit_optimistic_variance_floor")
BASELINES = ("rne_actual", "conditional_mse", "triangle_floor")


def configurations(risks):
    return [
        {"gamma": gamma, "bias": bias, "variance": variance, "alpha": alpha,
         "role": ("optimistic_admission_ceiling" if variance.startswith("credit")
                  else "numerical_envelope")}
        for gamma, bias, variance, alpha in product(GAMMAS, BIASES, VARIANCES, risks)
    ]


def check_old_controls(case, arrays, configs, budgets, receiver_curves):
    """Retain the old controls exactly; do not silently change their budgets."""
    for curve in case.receiver_record["curves"]:
        index = budgets.index(curve["relative_budget"])
        if arrays["baseline_rows"][0, index].sum(axis=-1).tolist() != curve["actual_feasible_rows"]:
            raise ValueError("Old deterministic feasible-row control changed")
        if receiver_curves[index, 0].sum(axis=-1).tolist() != curve["ideal_denominator_admissions"]:
            raise ValueError("Old numerical global-bound control changed")
    for curve in case.moment_record["curves"]:
        budget = budgets.index(curve["relative_budget"])
        matching = next(index for index, config in enumerate(configs) if
                        config["gamma"] == curve["gamma"]
                        and config["bias"] == ("measured_bias_squared" if curve["measured_bias"]
                                               else "bias_cap_squared")
                        and config["variance"] == "old_variance"
                        and config["alpha"] == curve["alpha"])
        if arrays["moment_rows"][matching, budget].sum(axis=-1).tolist() != curve["row_admissions"]:
            raise ValueError("Old moment row decisions changed")
        if arrays["moment_cohorts"][matching, budget].tolist() != curve["cohort_admissions"]:
            raise ValueError("Old moment cohort decisions changed")
        if arrays["baseline_cohorts"][0, budget].tolist() != curve["rne_cohort_feasible"]:
            raise ValueError("Old deterministic cohort control changed")
        if arrays["baseline_cohorts"][1, budget].tolist() != curve["sr_mean_cohort_feasible"]:
            raise ValueError("Old conditional-MSE control changed")


def evaluate_case(case, configs, budgets):
    reference = case.receiver["reference_squared"]
    summaries = {
        gamma: moment_metrics(case.moments, case.moment_record["gamma_" + gamma], case.group_sizes)
        for gamma in GAMMAS
    }
    exact = summaries["gershgorin"]
    baseline_energy = (
        case.receiver["actual_error_squared"], exact["conditional_mse"],
        exact["triangle_floor_squared"],
    )
    baseline_cohort_energy = (
        baseline_energy[0].sum(axis=-1), baseline_energy[1].sum(axis=-1),
        (np.sqrt(exact["exact_mean"].sum(axis=-1))
         + np.sqrt(exact["output_bias_squared"].sum(axis=-1)))**2,
    )
    arrays = {
        "baseline_rows": np.stack([within_budgets(value, reference, budgets) for value in baseline_energy]),
        "baseline_cohorts": np.stack([
            within_budgets(value, reference.sum(), budgets) for value in baseline_cohort_energy
        ]),
    }
    row_masks, cohort_masks = [], []
    for config in configs:
        fields = summaries[config["gamma"]]
        mean = fields["coarse_mean"]
        variance = fields[config["variance"]]
        bias = fields[config["bias"]]
        row_masks.append(within_budgets(
            radius_squared(mean, variance, bias, config["alpha"]), reference, budgets
        ))
        cohort_masks.append(within_budgets(
            radius_squared(mean.sum(axis=-1), variance.sum(axis=-1), bias.sum(axis=-1),
                           config["alpha"]), reference.sum(), budgets
        ))
    arrays["moment_rows"] = np.stack(row_masks)
    arrays["moment_cohorts"] = np.stack(cohort_masks)
    spectrum = spectral_intervals(
        case.receiver["gram"], case.moment_record["selected_matrix_shape"][1],
        case.receiver["source_delta_squared"], case.receiver["actual_error_squared"],
    )
    # G is an upper value of the ideal guard: its acceptance is a LOWER
    # admission count. F is a lower value: its acceptance is an UPPER count.
    arrays["spectral_admission_lower"] = within_budgets(spectrum["upper"], reference, budgets)
    arrays["spectral_admission_upper"] = within_budgets(spectrum["lower"], reference, budgets)
    arrays["eigenvalues_raw"] = spectrum["eigenvalues_raw"]
    arrays["eigenvalues_used"] = spectrum["eigenvalues_used"]
    actual = arrays["baseline_rows"][0]
    if np.any(arrays["spectral_admission_lower"] & ~arrays["spectral_admission_upper"]):
        raise ValueError("Numerical spectral admission bracket is inconsistent")
    if np.any(arrays["spectral_admission_upper"] & ~actual[:, None]):
        raise ValueError("Numerical spectral admission ceiling exceeds actual feasibility")
    for name in ("spectral_admission_lower", "spectral_admission_upper"):
        if not np.array_equal(arrays[name][:, -1], actual):
            raise ValueError("Full receiver-rank endpoint must equal the actual error gate")
        if np.any(arrays[name][:, :-1] & ~arrays[name][:, 1:]):
            raise ValueError("The numerical top-query admission curve is not monotone")
    for gamma, fields in summaries.items():
        for name in ("trace_variance", "credit_raw", "credit_optimistic_variance_floor"):
            arrays[gamma + "_" + name] = fields[name]
    check_old_controls(case, arrays, configs, budgets, arrays["spectral_admission_upper"])
    diagnostics = {
        **spectrum["diagnostics"],
        "zero_reference_rows": int((reference == 0).sum()),
        "nonzero_rne_error_at_zero_reference": int((case.receiver["actual_error_squared"][:, reference == 0] > 0).sum()),
        "valid_group_sizes": case.group_sizes.tolist(),
        "negative_credit_raw_counts": {
            gamma: int((fields["credit_raw"] < 0).sum()) for gamma, fields in summaries.items()
        },
    }
    return arrays, diagnostics


def summarize(records, configs, budgets):
    """Keep every width, budget, risk and rank; no favorable-case selection."""
    families = {}
    for record, arrays in records:
        family = record["network"]
        if family not in families:
            families[family] = {
                "cases": 0, "rows": 0,
                **{name: np.zeros(arrays[name].shape[:-1], dtype=np.int64)
                   for name in ("baseline_rows", "moment_rows", "spectral_admission_lower", "spectral_admission_upper")},
                **{name: np.zeros(arrays[name].shape, dtype=np.int64)
                   for name in ("baseline_cohorts", "moment_cohorts")},
            }
        totals = families[family]
        totals["cases"] += 1
        totals["rows"] += record["matrix_shape"][0]
        for name, value in arrays.items():
            if name in totals:
                totals[name] += value.sum(axis=-1) if name.endswith("rows") or name.startswith("spectral_") else value
    return {
        family: {name: value.tolist() if isinstance(value, np.ndarray) else value
                 for name, value in totals.items()}
        for family, totals in families.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    names = (Path(__file__).name, "saved_headroom_data.py", "saved_headroom_metrics.py",
             "experiment_evidence.py", "array_evidence_audit.py")
    provenance = source_provenance(ROOT, names)
    source_folder = args.output / "executed-source"
    source_folder.mkdir()
    for name in names:
        (source_folder / name).write_bytes((ROOT / "scripts" / name).read_bytes())
    with Capsule(MOMENTS) as moments, Capsule(RECEIVERS) as receivers:
        budgets = moments.report["relative_budgets"]
        risks = moments.report["risks"]
        if budgets != [0.005, 0.01, 0.02, 0.05] or risks != [0.05, 0.01, 0.001]:
            raise ValueError("The original prespecified budget/risk grid changed")
        configs = configurations(risks)
        report = {
            "status": "running", **provenance, "scope": __doc__,
            "bits": [4, 6, 8], "relative_budgets": budgets, "risks": risks,
            "baseline_methods": BASELINES, "moment_configurations": configs,
            "spectral_ranks": list(range(129)), "numeric_rtol": NUMERIC_RTOL,
            "threshold_slack": 0, "whole_network_or_native_guarantee": False,
            "cohort_variance_assumes_independent_matrix_row_draws": True,
            "input_capsules": {"moments": moments.manifest["capsule_sha256"],
                               "receivers": receivers.manifest["capsule_sha256"]},
            "cases": [],
        }
        records = []
        for case in joined_cases(moments, receivers):
            arrays, diagnostics = evaluate_case(case, configs, budgets)
            path = args.output / f"case{case.index:03d}.npz"
            np.savez_compressed(path, **arrays)
            record = {
                "index": case.index, "network": case.moment_record["network"],
                "matrix_shape": case.moment_record["selected_matrix_shape"],
                "moment_statistics_sha256": case.moment_record["statistics_sha256"],
                "receiver_statistics_sha256": case.receiver_record["statistics_sha256"],
                "statistics": path.name, "statistics_sha256": sha256(path.read_bytes()).hexdigest(),
                "diagnostics": diagnostics,
            }
            report["cases"].append(record)
            records.append((record, arrays))
            print(json.dumps({"case": case.index, "network": record["network"], "status": "complete"}), flush=True)
        report["families"] = summarize(records, configs, budgets)
        report["status"] = "complete"
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "complete", "cases": len(report["cases"]),
                      "rows": sum(value["rows"] for value in report["families"].values())}))


if __name__ == "__main__":
    main()
