"""Prescreen denominator removal and paid fallback using saved radius profiles.

This evaluates classical norm-gate brackets, not candidate draws or device
execution. Radii describe the existing ideal real-product error model with
zero additional kernel-error allowance; finite-kernel contracts remain open.
"""

import argparse
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path

import numpy as np

from bernoulli_mgf import cohort_profile, radius_squared as mgf_radius
from experiment_evidence import source_provenance
from retirement_headroom import (
    PAIR_PRICES, REGIONS, admission_regions, normalized_cost_bounds, service_demand,
)
from saved_headroom_data import Capsule, MOMENTS, RECEIVERS, ROOT, joined_cases
from saved_headroom_metrics import moment_metrics, radius_squared as moment_radius


MGF = ROOT / "reports/statistics/2026-12-11-saved-mgf"
METHODS = ("cantelli", "hoeffding", "hull", "portfolio")
GAMMAS = ("gershgorin", "spectral_numerical")
BIASES = ("bias_cap_squared", "measured_bias_squared", "output_bias_squared")


def radii(case, saved, configurations):
    cache = {}
    for gamma, bias, risk in product(GAMMAS, BIASES, (0.05, 0.01, 0.001)):
        fields = moment_metrics(case.moments, case.moment_record["gamma_" + gamma], case.group_sizes)
        b = fields[bias]
        values = {"cantelli": (
            moment_radius(fields["coarse_mean"], fields["old_variance"], b, risk),
            moment_radius(fields["coarse_mean"].sum(axis=-1), fields["old_variance"].sum(axis=-1), b.sum(axis=-1), risk),
        )}
        for method in ("hoeffding", "hull"):
            profile = {name: saved[f"{gamma}_{method}_{name}"]
                       for name in ("mean", "operator", "squared_trace")}
            if any(value.shape != b.shape or not np.isfinite(value).all() or np.any(value < 0)
                   for value in profile.values()):
                raise ValueError("Invalid previously audited MGF profile")
            values[method] = (mgf_radius(profile, b, risk),
                              mgf_radius(cohort_profile(profile), b.sum(axis=-1), risk))
        values["portfolio"] = tuple(np.minimum.reduce([value[level] for value in values.values()])
                                     for level in range(2))
        for method, value in values.items():
            cache[gamma, bias, risk, method] = value
    return tuple(np.stack([cache[c["gamma"], c["bias"], c["alpha"], c["method"]][level]
                           for c in configurations]) for level in range(2))


def add_family(totals, record, arrays, configurations):
    family = record["network"]
    demand = record["service_demand"]
    if family not in totals:
        shape = arrays["region_cohorts"].shape
        totals[family] = {
            "cases": 0, "rows": 0, "high_issues": 0, "cheap_issues": 0,
            "region_rows": np.zeros((3, *shape), dtype=np.int64),
            "region_cohorts": np.zeros((3, *shape), dtype=np.int64),
            **{name: np.zeros((3, *shape), dtype=np.float64)
               for name in ("row_cost_lower", "row_cost_upper", "cohort_cost_lower", "cohort_cost_upper")},
        }
    fields = totals[family]
    fields["cases"] += 1
    fields["rows"] += record["matrix_shape"][0]
    fields["high_issues"] += demand["high_issues"]
    fields["cheap_issues"] += demand["cheap_issues"]
    for region in range(3):
        fields["region_rows"][region] += (arrays["region_rows"] == region).sum(axis=-1)
        fields["region_cohorts"][region] += arrays["region_cohorts"] == region
    ratio = demand["cheap_issues"] / demand["high_issues"]
    for index, config in enumerate(configurations):
        for price_index, price in enumerate(PAIR_PRICES):
            for level in ("row", "cohort"):
                regions = arrays["region_rows" if level == "row" else "region_cohorts"][index]
                bounds = normalized_cost_bounds(regions, config["alpha"], ratio, price)
                for side, value in zip(("lower", "upper"), bounds, strict=True):
                    weighted = (value.sum(axis=-1) * demand["high_issues_per_row"]
                                if level == "row" else value * demand["high_issues"])
                    fields[f"{level}_cost_{side}"][price_index, index] += weighted


def check_old_counts(families, configurations, previous):
    for family, fields in families.items():
        for index, config in enumerate(configurations):
            if config["method"] == "portfolio":
                continue
            old_configs = (previous["previous_headroom_configurations"] if config["method"] == "cantelli"
                           else previous["configurations"])
            old_index = next(i for i, c in enumerate(old_configs) if
                             all(c[key] == config[key] for key in ("gamma", "bias", "alpha"))
                             and (c.get("variance") == "old_variance" if config["method"] == "cantelli"
                                  else c.get("method") == config["method"]))
            old_family = (previous["previous_headroom_families"] if config["method"] == "cantelli"
                          else previous["families"])[family]
            for level in ("rows", "cohorts"):
                observed = fields["region_" + level][1:, index].sum(axis=0).tolist()
                key = ("moment_" if config["method"] == "cantelli" else "mgf_") + level
                if observed != old_family[key][old_index]:
                    raise ValueError("Original oracle-admission control changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.resolve().relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    names = (Path(__file__).name, "retirement_headroom.py", "saved_headroom_data.py",
             "saved_headroom_metrics.py", "bernoulli_mgf.py", "experiment_evidence.py", "array_evidence_audit.py")
    provenance = source_provenance(ROOT, names)
    source_folder = output / "executed-source"
    source_folder.mkdir()
    for name in names:
        (source_folder / name).write_bytes((ROOT / "scripts" / name).read_bytes())
    with Capsule(MOMENTS) as moments, Capsule(RECEIVERS) as receivers, Capsule(MGF) as mgf:
        budgets, risks = mgf.report["relative_budgets"], mgf.report["risks"]
        if budgets != [0.005, 0.01, 0.02, 0.05] or risks != [0.05, 0.01, 0.001]:
            raise ValueError("The complete original grid is required")
        if mgf.report["input_capsules"] != {"moments": moments.manifest["capsule_sha256"],
                                           "receivers": receivers.manifest["capsule_sha256"]}:
            raise ValueError("The audited MGF result uses different inputs")
        configurations = [dict(gamma=gamma, bias=bias, alpha=risk, method=method)
                          for gamma, bias, risk, method in product(GAMMAS, BIASES, risks, METHODS)]
        report = {
            "status": "running", **provenance, "scope": __doc__, "bits": [4, 6, 8],
            "relative_budgets": budgets, "risks": risks, "configurations": configurations,
            "regions": REGIONS, "pair_prices": PAIR_PRICES, "threshold_slack": 0,
            "zero_additional_kernel_error_allowance_is_an_optimistic_prescreen": True,
            "candidate_draws_or_live_gate_executed": False,
            "joint_rng_native_task_or_energy_guarantee_validated": False,
            "cost_unit": "BF16 K128 issue equivalents under a proposed integer K256 carrier; selected panels only",
            "observer_cost_included": False, "retention_and_scalar_work_recorded_separately": True,
            "conditional_joint_mgf_law_required_for_mgf_and_portfolio": True,
            "input_capsules": {"moments": moments.manifest["capsule_sha256"],
                               "receivers": receivers.manifest["capsule_sha256"],
                               "mgf": mgf.manifest["capsule_sha256"]},
            "input_mgf_report_sha256": sha256(mgf.report_bytes).hexdigest(),
            "cases": [], "families": {},
        }
        for case in joined_cases(moments, receivers):
            old = mgf.report["cases"][case.index]
            if old["moment_statistics_sha256"] != case.moment_record["statistics_sha256"] or old["receiver_statistics_sha256"] != case.receiver_record["statistics_sha256"]:
                raise ValueError("The MGF source-case binding changed")
            with np.load(io.BytesIO(mgf.statistics_bytes(old)), allow_pickle=False) as data:
                saved = {name: data[name].copy() for name in data.files}
            row_radius, cohort_radius = radii(case, saved, configurations)
            reference = case.receiver["reference_squared"]
            arrays = {"radius_rows_squared": row_radius, "radius_cohorts_squared": cohort_radius,
                      "region_rows": np.stack([admission_regions(r, reference, budgets) for r in row_radius]),
                      "region_cohorts": np.stack([admission_regions(r, reference.sum(), budgets) for r in cohort_radius])}
            path = output / f"case{case.index:03d}.npz"
            np.savez_compressed(path, **arrays)
            shape = case.moment_record["selected_matrix_shape"]
            record = dict(index=case.index, network=case.moment_record["network"], matrix_shape=shape,
                          moment_statistics_sha256=case.moment_record["statistics_sha256"],
                          receiver_statistics_sha256=case.receiver_record["statistics_sha256"],
                          mgf_statistics_sha256=old["statistics_sha256"],
                          service_demand=service_demand(*shape), statistics=path.name,
                          statistics_sha256=sha256(path.read_bytes()).hexdigest())
            report["cases"].append(record)
            add_family(report["families"], record, arrays, configurations)
            print(json.dumps({"case": case.index, "status": "complete"}), flush=True)
        check_old_counts(report["families"], configurations, mgf.report)
        for fields in report["families"].values():
            for name, value in fields.items():
                if isinstance(value, np.ndarray):
                    fields[name] = (value / fields["high_issues"] if "cost_" in name else value).tolist()
        report["status"] = "complete"
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "complete", "cases": len(report["cases"]), "rows": 1888}))


if __name__ == "__main__":
    main()
