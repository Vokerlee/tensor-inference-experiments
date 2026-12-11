"""Independent scalar-radius/region and count-based fallback-price replay.

Previously audited, hash-bound MGF profiles are input evidence, not recomputed
neural products. No new producer or retirement metric function is imported.
"""

import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from audit_saved_headroom import (
    FOLDERS, ROOT, input_arrays, open_input, radius as cantelli, scalar_fields,
)
from audit_saved_mgf import scalar_radius as exponential


RTOL = 1e-10
GAMMAS = ("gershgorin", "spectral_numerical")
BIASES = ("bias_cap_squared", "measured_bias_squared", "output_bias_squared")
METHODS = ("cantelli", "hoeffding", "hull", "portfolio")
PRICES = (1.0, 1.25, 1.5)


def independently_replay_radii(moment, profile, metadata, configs):
    rows, reduction, _ = metadata["selected_matrix_shape"]
    sizes = [min(256, reduction - first) for first in range(0, reduction, 256)]
    fields = {(gamma, width): [scalar_fields(moment, width, row, metadata["gamma_" + gamma], sizes)
                              for row in range(rows)]
              for gamma, width in product(GAMMAS, range(3))}
    row_values = np.empty((72, 3, rows))
    whole_values = np.empty((72, 3))
    for index, config in enumerate(configs):
        if config["method"] == "portfolio":
            row_values[index] = row_values[index - 3:index].min(axis=0)
            whole_values[index] = whole_values[index - 3:index].min(axis=0)
            continue
        for width in range(3):
            current = fields[config["gamma"], width]
            bias = [value[config["bias"]] for value in current]
            risk = config["alpha"]
            if config["method"] == "cantelli":
                mean = [v["coarse_mean"] for v in current]
                variance = [v["old_variance"] for v in current]
                row_values[index, width] = [cantelli(*v, risk) for v in zip(mean, variance, bias, strict=True)]
                whole_values[index, width] = cantelli(math.fsum(mean), math.fsum(variance), math.fsum(bias), risk)
            else:
                names = [f"{config['gamma']}_{config['method']}_{name}" for name in ("mean", "operator", "squared_trace")]
                mean, operator, trace = [list(map(float, profile[name][width])) for name in names]
                row_values[index, width] = [exponential(*v, risk) for v in zip(mean, operator, trace, bias, strict=True)]
                whole_values[index, width] = exponential(math.fsum(mean), max(operator), math.fsum(trace), math.fsum(bias), risk)
    return row_values, whole_values


def scalar_regions(radii, norms, budgets):
    expected = np.empty((72, 4, *radii.shape[1:]), dtype=np.uint8)
    flat = radii.reshape(72, 3, -1)
    norms = list(map(float, np.atleast_1d(norms)))
    output = expected.reshape(72, 4, 3, -1)
    for index, b, width, row in product(range(72), range(4), range(3), range(flat.shape[-1])):
        r = float(flat[index, width, row])
        epsilon, norm = budgets[b], norms[row]
        possible = r <= epsilon * epsilon * norm
        definite = r * (1 + 2 * epsilon)**2 <= epsilon * epsilon * norm
        output[index, b, width, row] = 2 if definite else int(possible)
    return expected


def demand(shape):
    rows, reduction, columns = shape
    if columns != 128:
        raise ValueError("An N128 panel is required")
    high, low = math.ceil(reduction / 128), math.ceil(reduction / 256)
    return dict(high_issues_per_row=high, cheap_issues_per_row=low,
                high_issues=rows * high, cheap_issues=rows * low,
                original_bf16_source_bytes=2 * rows * reduction,
                int8_carrier_source_bytes=rows * reduction,
                w8_panel_payload_bytes=reduction * columns,
                bf16_weight_reconstruction_bytes=2 * reduction * columns,
                fp32_result_bytes=4 * rows * columns, norm_squares=rows * columns,
                cohort_norm_additions=rows * columns - 1,
                separate_row_norm_additions=rows * (columns - 1))


def aggregate(totals, record, row_regions, cohort_regions, configs):
    service = demand(record["matrix_shape"])
    if record["service_demand"] != service:
        raise ValueError("Native tail, work or retention accounting changed")
    row_counts = np.stack([(row_regions == region).sum(axis=-1) for region in range(3)])
    cohort_counts = np.stack([cohort_regions == region for region in range(3)])
    fields = totals.setdefault(record["network"], dict(cases=0, rows=0, high_issues=0, cheap_issues=0))
    fields["cases"] += 1
    fields["rows"] += record["matrix_shape"][0]
    fields["high_issues"] += service["high_issues"]
    fields["cheap_issues"] += service["cheap_issues"]
    alpha = np.array([c["alpha"] for c in configs])[:, None, None]
    for name, value in (("region_rows", row_counts), ("region_cohorts", cohort_counts)):
        fields[name] = fields.get(name, np.zeros(value.shape, dtype=np.int64)) + value
    for level, counts, unit in (("row", row_counts, service["high_issues_per_row"]),
                                ("cohort", cohort_counts, service["high_issues"])):
        no, band, good = counts.astype(np.float64)
        rejection_lower = no * (1 - alpha)
        rejection_upper = no + band + good * alpha
        for side, rejection in (("lower", rejection_lower), ("upper", rejection_upper)):
            # Independent count formula: sum cheap work once, then price the
            # expected additional reference work by categorical region counts.
            values = np.stack([service["cheap_issues"] + price * unit * rejection for price in PRICES])
            key = level + "_cost_" + side
            fields[key] = fields.get(key, np.zeros_like(values)) + values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory.resolve()
    directory.relative_to(ROOT / "results")
    raw = (directory / "report.json").read_bytes()
    report = json.loads(raw)
    configs = [dict(gamma=g, bias=b, alpha=a, method=m)
               for g, b, a, m in product(GAMMAS, BIASES, (0.05, 0.01, 0.001), METHODS)]
    if (report["status"] != "complete" or len(report["cases"]) != 20
            or report["bits"] != [4, 6, 8] or report["configurations"] != configs
            or report["relative_budgets"] != [0.005, 0.01, 0.02, 0.05]
            or report["risks"] != [0.05, 0.01, 0.001] or report["pair_prices"] != list(PRICES)):
        raise ValueError("The complete prespecified diagnostic is required")
    if report["candidate_draws_or_live_gate_executed"] or report["joint_rng_native_task_or_energy_guarantee_validated"] or report["observer_cost_included"]:
        raise ValueError("A prescreen cannot claim execution, physical validity or included observer cost")
    first, p1, moments, _, m1 = open_input(FOLDERS[0])
    second, p2, receivers, receiver_hash, m2 = open_input(FOLDERS[1])
    third, p3, mgf, mgf_hash, m3 = open_input(ROOT / "reports/statistics/2026-12-11-saved-mgf")
    if (moments["reference_report_sha256"] != receiver_hash or report["input_mgf_report_sha256"] != mgf_hash
            or report["input_capsules"] != dict(moments=m1["capsule_sha256"], receivers=m2["capsule_sha256"], mgf=m3["capsule_sha256"])):
        raise ValueError("Input evidence ancestry changed")
    totals = {}
    try:
        for index, (record, left, right, prior) in enumerate(zip(report["cases"], moments["cases"], receivers["cases"], mgf["cases"], strict=True)):
            if (record["index"] != index or record["network"] != left["network"] or record["matrix_shape"] != left["selected_matrix_shape"]
                    or left["selected_rows"] != right["selected_rows"]
                    or record["moment_statistics_sha256"] != left["statistics_sha256"]
                    or record["receiver_statistics_sha256"] != right["statistics_sha256"]
                    or record["mgf_statistics_sha256"] != prior["statistics_sha256"]):
                raise ValueError("Case identity or profile binding changed")
            path = directory / record["statistics"]
            if sha256(path.read_bytes()).hexdigest() != record["statistics_sha256"]:
                raise ValueError("Output bytes changed")
            with np.load(path, allow_pickle=False) as data:
                saved = {name: data[name].copy() for name in data.files}
            moment = input_arrays(first, p1, left)
            receiver = input_arrays(second, p2, right)
            profiles = input_arrays(third, p3, prior)
            rows, whole = independently_replay_radii(moment, profiles, left, configs)
            np.testing.assert_allclose(saved["radius_rows_squared"], rows, rtol=RTOL, atol=0)
            np.testing.assert_allclose(saved["radius_cohorts_squared"], whole, rtol=RTOL, atol=0)
            row_regions = scalar_regions(rows, receiver["reference_squared"], report["relative_budgets"])
            cohort_regions = scalar_regions(whole, math.fsum(map(float, receiver["reference_squared"])), report["relative_budgets"])
            if not np.array_equal(row_regions, saved["region_rows"]) or not np.array_equal(cohort_regions, saved["region_cohorts"]):
                raise ValueError("Independent squared-inequality region decisions differ")
            if saved["region_rows"].dtype != np.uint8 or saved["region_cohorts"].dtype != np.uint8:
                raise ValueError("Region arrays must use the recorded categorical dtype")
            aggregate(totals, record, row_regions, cohort_regions, configs)
    finally:
        first.close()
        second.close()
        third.close()
    for family, fields in totals.items():
        for name, value in fields.items():
            expected = value / fields["high_issues"] if "cost_" in name else value
            actual = report["families"][family][name]
            if "cost_" in name:
                np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0)
            elif not np.array_equal(actual, expected):
                raise ValueError("Independent aggregate counts differ")
    if sum(f["rows"] for f in totals.values()) != 1888:
        raise ValueError("The complete row corpus is required")
    result = dict(status="complete", cases=20, rows=1888,
                  row_region_decisions=72 * 4 * 3 * 1888, cohort_region_decisions=72 * 4 * 3 * 20,
                  report_sha256=sha256(raw).hexdigest(), auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  source_mgf_profiles_recomputed=False, source_mgf_profiles_previously_audited_and_hash_bound=True,
                  numerical_comparison_rtol=RTOL, threshold_slack=0,
                  candidate_draws_native_contract_or_energy_validated=False)
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
