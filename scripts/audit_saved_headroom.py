"""Independent scalar replay of saved headroom decisions, without probe imports.

Original statistics are hash-bound, not reconstructed from raw model inputs.
SVD checks the recorded spectrum numerically; scalar decisions are replayed
conditional on that spectrum. This is not a certified eigenvalue enclosure.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import io
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RTOL = 1e-10
FOLDERS = (
    ROOT / "reports/statistics/2026-12-10-conditional-moments",
    ROOT / "reports/statistics/2026-12-10-receiver-witness",
)
MASKS = {
    "baseline_rows", "baseline_cohorts", "moment_rows", "moment_cohorts",
    "spectral_admission_lower", "spectral_admission_upper",
}


def open_input(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = (directory / "evidence.zip").read_bytes()
    if sha256(raw).hexdigest() != manifest["capsule_sha256"]:
        raise ValueError("Input capsule hash changed")
    archive = zipfile.ZipFile(io.BytesIO(raw))
    if sorted(archive.namelist()) != sorted(manifest["members"]):
        raise ValueError("Input capsule member list changed")
    for name, digest in manifest["members"].items():
        if sha256(archive.read(name)).hexdigest() != digest:
            raise ValueError("Input capsule member hash changed")
    result_directory = manifest.get("result_directory")
    prefix = result_directory + "/" if result_directory else ""
    report_bytes = archive.read(prefix + "report.json")
    return archive, prefix, json.loads(report_bytes), sha256(report_bytes).hexdigest(), manifest


def input_arrays(archive, prefix, record):
    raw = archive.read(prefix + record["statistics"])
    if sha256(raw).hexdigest() != record["statistics_sha256"]:
        raise ValueError("Input case statistics changed")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def scalar_fields(moment, width, row, gamma, sizes):
    groups = moment["group_mean"][width, row]
    coarse = math.fsum(map(float, groups))
    mean = math.fsum(map(float, moment["exact_mean"][width, row]))
    bias = float(moment["bias_output_squared"][width, row])
    maximum = max(map(float, moment["group_maximum"][width, row]))
    h = math.fsum(map(float, moment["fourth_upper"][width, row]))
    old = 2 * gamma * maximum * coarse + h
    trace = h + min(2 * gamma * maximum * coarse, 2 * coarse * coarse)
    credit = 6 * math.fsum(float(value)**2 / size for value, size in zip(groups, sizes, strict=True))
    return {
        "coarse_mean": coarse, "conditional_mse": mean + bias,
        "triangle_floor": (math.sqrt(mean) + math.sqrt(bias))**2,
        "exact_mean": mean, "output_bias_squared": bias,
        "old_variance": old, "trace_variance": trace,
        "credit_raw": trace - credit,
        "credit_optimistic_variance_floor": max(0, trace - credit),
        "bias_cap_squared": gamma * math.fsum(map(float, moment["bias_cap"][width, row])),
        "measured_bias_squared": gamma * math.fsum(map(float, moment["measured_bias"][width, row])),
    }


def radius(mean, variance, bias, risk):
    return (math.sqrt(bias) + math.sqrt(mean + math.sqrt(variance * (1 / risk - 1))))**2


def check_case(output, moment, receiver, metadata, report):
    rows, reduction, columns = metadata["selected_matrix_shape"]
    sizes = [min(256, reduction - first) for first in range(0, reduction, 256)]
    if columns != 128 or reduction <= columns or sizes != output["diagnostics"]["valid_group_sizes"]:
        raise ValueError("Case geometry or valid tail size changed")
    if not np.array_equal(moment["reference_squared"], receiver["reference_squared"]):
        raise ValueError("Input reference rows changed")
    expected = {}
    with np.load(output["path"], allow_pickle=False) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    for name in MASKS:
        if arrays[name].dtype != np.bool_:
            raise ValueError("Decision arrays must have boolean dtype")
        expected[name] = np.zeros_like(arrays[name])
    raw_spectrum = arrays["eigenvalues_raw"]
    used = np.maximum(raw_spectrum, 0)
    if not np.array_equal(used, arrays["eigenvalues_used"]):
        raise ValueError("Recorded diagnostic spectrum flooring changed")
    svd = np.linalg.svd(receiver["gram"], compute_uv=False)
    absolute = RTOL * max(float(svd[0]), np.finfo(np.float64).tiny)
    np.testing.assert_allclose(used, svd, rtol=RTOL, atol=absolute)
    negative = int((raw_spectrum < 0).sum())
    if negative != output["diagnostics"]["negative_eigenvalues"]:
        raise ValueError("Negative computed eigenvalues were not recorded")
    b = float(used[0])
    norm = list(map(float, receiver["reference_squared"]))
    norm_total = math.fsum(norm)
    configurations = report["moment_configurations"]
    checked = 0
    for width in range(3):
        fields = {
            gamma: [scalar_fields(moment, width, row, metadata["gamma_" + gamma], sizes)
                    for row in range(rows)]
            for gamma in ("gershgorin", "spectral_numerical")
        }
        base = fields["gershgorin"]
        baseline = [
            list(map(float, receiver["actual_error_squared"][width])),
            [value["conditional_mse"] for value in base],
            [value["triangle_floor"] for value in base],
        ]
        whole = [math.fsum(baseline[0]), math.fsum(baseline[1]),
                 (math.sqrt(math.fsum(value["exact_mean"] for value in base))
                  + math.sqrt(math.fsum(value["output_bias_squared"] for value in base)))**2]
        for budget_index, epsilon in enumerate(report["relative_budgets"]):
            for method in range(3):
                expected["baseline_rows"][method, budget_index, width] = [
                    value <= epsilon**2 * reference
                    for value, reference in zip(baseline[method], norm, strict=True)
                ]
                expected["baseline_cohorts"][method, budget_index, width] = whole[method] <= epsilon**2 * norm_total
            for index, config in enumerate(configurations):
                selected = fields[config["gamma"]]
                values = [radius(value["coarse_mean"], value[config["variance"]],
                                 value[config["bias"]], config["alpha"]) for value in selected]
                expected["moment_rows"][index, budget_index, width] = [
                    value <= epsilon**2 * reference
                    for value, reference in zip(values, norm, strict=True)
                ]
                cohort = radius(
                    math.fsum(value["coarse_mean"] for value in selected),
                    math.fsum(value[config["variance"]] for value in selected),
                    math.fsum(value[config["bias"]] for value in selected), config["alpha"],
                )
                expected["moment_cohorts"][index, budget_index, width] = cohort <= epsilon**2 * norm_total
            for rank in range(129):
                for row in range(rows):
                    e = float(receiver["source_delta_squared"][width, row])
                    d = float(receiver["actual_error_squared"][width, row])
                    if rank == 0:
                        low = high = b * e
                    elif rank == 128 or b == 0:
                        low = high = d
                    else:
                        a = float(used[rank])
                        low = max(d, a * e)
                        high = a * e + ((b - a) / b) * d
                    threshold = epsilon**2 * norm[row]
                    expected["spectral_admission_lower"][budget_index, rank, width, row] = high <= threshold
                    expected["spectral_admission_upper"][budget_index, rank, width, row] = low <= threshold
                    checked += 2
        for gamma, selected in fields.items():
            for name in ("trace_variance", "credit_raw", "credit_optimistic_variance_floor"):
                np.testing.assert_allclose(
                    arrays[gamma + "_" + name][width], [value[name] for value in selected],
                    rtol=RTOL, atol=0,
                )
    for name, values in expected.items():
        if not np.array_equal(values, arrays[name]):
            count = int((values != arrays[name]).sum())
            raise ValueError(f"Independent scalar replay differs in {name}: {count}")
    return arrays, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.relative_to(ROOT / "results")
    raw = (directory / "report.json").read_bytes()
    report = json.loads(raw)
    if report["status"] != "complete" or len(report["cases"]) != 20:
        raise ValueError("The complete twenty-case output is required")
    if report["bits"] != [4, 6, 8] or report["spectral_ranks"] != list(range(129)):
        raise ValueError("Widths or complete rank grid changed")
    if report["relative_budgets"] != [0.005, 0.01, 0.02, 0.05] or report["risks"] != [0.05, 0.01, 0.001]:
        raise ValueError("The complete original budget/risk grid is required")
    expected_configs = [
        {"gamma": gamma, "bias": bias, "variance": variance, "alpha": alpha,
         "role": "optimistic_admission_ceiling" if variance.startswith("credit") else "numerical_envelope"}
        for gamma, bias, variance, alpha in product(
            ("gershgorin", "spectral_numerical"),
            ("bias_cap_squared", "measured_bias_squared", "output_bias_squared"),
            ("old_variance", "trace_variance", "credit_optimistic_variance_floor"),
            (0.05, 0.01, 0.001),
        )
    ]
    if report["moment_configurations"] != expected_configs or report["baseline_methods"] != ["rne_actual", "conditional_mse", "triangle_floor"]:
        raise ValueError("Diagnostic methods, roles or configurations changed")
    first, first_prefix, moments, _, first_manifest = open_input(FOLDERS[0])
    second, second_prefix, receivers, second_hash, second_manifest = open_input(FOLDERS[1])
    totals = defaultdict(dict)
    rows_checked = decisions = 0
    try:
        if moments["reference_report_sha256"] != second_hash:
            raise ValueError("Input report ancestry changed")
        if report["input_capsules"] != {"moments": first_manifest["capsule_sha256"],
                                        "receivers": second_manifest["capsule_sha256"]}:
            raise ValueError("Output names different input capsules")
        for index, (output, left, right) in enumerate(zip(
            report["cases"], moments["cases"], receivers["cases"], strict=True
        )):
            if output["index"] != index or output["network"] != left["network"] or output["matrix_shape"] != left["selected_matrix_shape"]:
                raise ValueError("Output case order, family or shape changed")
            if left["selected_rows"] != right["selected_rows"] or left["selected_matrix_shape"] != right["selected_matrix_shape"]:
                raise ValueError("Original source-row identity changed")
            path = directory / output["statistics"]
            if sha256(path.read_bytes()).hexdigest() != output["statistics_sha256"]:
                raise ValueError("Output statistics bytes changed")
            if output["moment_statistics_sha256"] != left["statistics_sha256"] or output["receiver_statistics_sha256"] != right["statistics_sha256"]:
                raise ValueError("Output case is bound to different inputs")
            moment = input_arrays(first, first_prefix, left)
            receiver = input_arrays(second, second_prefix, right)
            arrays, count = check_case({**output, "path": path}, moment, receiver, left, report)
            decisions += count
            rows = left["selected_matrix_shape"][0]
            rows_checked += rows
            family = totals[output["network"]]
            family["cases"] = family.get("cases", 0) + 1
            family["rows"] = family.get("rows", 0) + rows
            for name in MASKS:
                value = arrays[name]
                if name.endswith("rows") or name.startswith("spectral_"):
                    value = value.sum(axis=-1)
                if name not in family:
                    family[name] = np.zeros(value.shape, dtype=np.int64)
                family[name] += value
    finally:
        first.close()
        second.close()
    actual = {family: {name: value.tolist() if isinstance(value, np.ndarray) else value
                       for name, value in fields.items()} for family, fields in totals.items()}
    if actual != report["families"] or rows_checked != 1888:
        raise ValueError("Aggregate counts or complete row coverage changed")
    result = {
        "status": "complete", "cases": 20, "rows": rows_checked,
        "spectral_scalar_decisions": decisions, "report_sha256": sha256(raw).hexdigest(),
        "auditor_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "threshold_slack": 0, "numerical_comparison_rtol": RTOL,
        "spectrum_check": "independent SVD consistency; scalar replay uses the recorded spectrum",
        "raw_neural_products_reconstructed": False, "eigenvalue_enclosures_certified": False,
        "scope": "saved-statistics numerical diagnostic only, not a neural/native/energy guarantee",
    }
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
