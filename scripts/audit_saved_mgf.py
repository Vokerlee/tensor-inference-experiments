"""Independent supporting-line and scalar replay of the actual MGF screen.

No producer, hull builder or MGF metric function is imported. Input capsule
readers come from the separate previous auditor. This verifies numerical
formulas and decisions, not a physical generator's joint probability law.
"""

import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import zipfile

import numpy as np

from audit_saved_headroom import FOLDERS, ROOT, input_arrays, open_input


RTOL = 1e-10
GAMMAS = ("gershgorin", "spectral_numerical")
METHODS = ("hoeffding", "ratio", "hull")
BIASES = ("bias_cap_squared", "measured_bias_squared", "output_bias_squared")
MASKS = ("mgf_rows", "mgf_cohorts", "baseline_rows", "baseline_cohorts")


def checked_table(record):
    variance = np.array([m * (256 - m) / 65536 for m in range(129)])
    proxy = np.array([0.0] + [(128 - m) / (256 * (math.log(256 - m) - math.log(m)))
                             for m in range(1, 128)] + [0.25])
    np.testing.assert_array_equal(record["variance"], variance)
    np.testing.assert_allclose(record["proxy"], proxy, rtol=RTOL, atol=0)
    indices = record["upper_hull"]
    if indices != sorted(set(indices)) or indices[0] != 0 or indices[-1] != 128:
        raise ValueError("The source-law hull does not cover the complete grid")
    x, y = variance[indices], proxy[indices]
    slopes = np.diff(y) / np.diff(x)
    offsets = y[:-1] - slopes * x[:-1]
    if np.any(np.diff(slopes) > RTOL):
        raise ValueError("The recorded upper hull is not numerically concave")
    if any(np.any(variance * slope + offset < proxy - RTOL) for slope, offset in zip(slopes, offsets, strict=True)):
        raise ValueError("A hull line fails to upper-bound a finite probability point")
    return variance, proxy, slopes, offsets


def independent_profiles(moment, sizes, table):
    variance, proxy, slopes, offsets = table
    step2 = np.ldexp(np.ones_like(moment["group_variance"]), 2 * moment["exponents"])
    total = moment["group_variance"]
    normalized = total / step2
    mean_probability_variance = normalized / sizes
    # Supporting-line minimum differs from the producer's interpolation path.
    envelope = np.full(total.shape, np.inf)
    for slope, offset in zip(slopes, offsets, strict=True):
        envelope = np.minimum(envelope, slope * mean_probability_variance + offset)
    lookup = {float(v): max(map(float, proxy[:index + 1])) for index, v in enumerate(variance)}
    maxima = np.array([lookup[float(value)] for value in (moment["group_maximum"] / step2).flat]).reshape(total.shape) * step2
    coefficient = np.zeros_like(total)
    np.divide(moment["group_mean"], total, out=coefficient, where=total != 0)
    ratio = max(float(k / v) for k, v in zip(proxy[1:], variance[1:], strict=True))
    return {
        "hoeffding": {"mean": (coefficient * step2 * sizes * (total != 0) / 4).sum(axis=-1),
                      "maximum": np.where(total != 0, step2 / 4, 0).max(axis=-1)},
        "ratio": {"mean": ratio * moment["group_mean"].sum(axis=-1),
                  "maximum": maxima.max(axis=-1)},
        "hull": {"mean": (coefficient * step2 * sizes * envelope).sum(axis=-1),
                 "maximum": maxima.max(axis=-1)},
    }


def scalar_radius(mean, operator, trace, bias, risk):
    t = math.log(1 / risk)
    return (math.sqrt(bias) + math.sqrt(mean + 2 * math.sqrt(trace * t) + 2 * operator * t))**2


def audit_case(output, moment, receiver, metadata, report, table):
    rows, reduction, columns = metadata["selected_matrix_shape"]
    sizes = np.array([min(256, reduction - first) for first in range(0, reduction, 256)])
    if columns != 128 or output["valid_group_sizes"] != sizes.tolist():
        raise ValueError("The valid native-group geometry changed")
    path = output["path"]
    if sha256(path.read_bytes()).hexdigest() != output["statistics_sha256"]:
        raise ValueError("Output statistics bytes changed")
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in data.files}
    profiles = independent_profiles(moment, sizes, table)
    if arrays["mgf_rows"].shape != (54, 4, 3, rows) or arrays["mgf_cohorts"].shape != (54, 4, 3):
        raise ValueError("The complete MGF decision grid is required")
    if arrays["baseline_rows"].shape != (2, 4, 3, rows) or arrays["baseline_cohorts"].shape != (2, 4, 3):
        raise ValueError("The baseline decision grid changed")
    for name in MASKS:
        if arrays[name].dtype != np.bool_:
            raise ValueError("Decision arrays must be boolean")
    reference = receiver["reference_squared"]
    reference_total = math.fsum(map(float, reference))
    expected = {name: np.zeros_like(arrays[name]) for name in MASKS}
    for width in range(3):
        baseline = (receiver["actual_error_squared"][width],
                    moment["exact_mean"][width].sum(axis=-1) + moment["bias_output_squared"][width])
        for b, epsilon in enumerate(report["relative_budgets"]):
            for index, energy in enumerate(baseline):
                expected["baseline_rows"][index, b, width] = energy <= epsilon**2 * reference
                expected["baseline_cohorts"][index, b, width] = math.fsum(map(float, energy)) <= epsilon**2 * reference_total
        for index, config in enumerate(report["configurations"]):
            gamma = metadata["gamma_" + config["gamma"]]
            fields = profiles[config["method"]]
            mean = list(map(float, fields["mean"][width]))
            operator = [gamma * float(v) for v in fields["maximum"][width]]
            trace = [min(a * b, a * a) for a, b in zip(mean, operator, strict=True)]
            for name, value in (("mean", mean), ("operator", operator), ("squared_trace", trace)):
                np.testing.assert_allclose(arrays[f"{config['gamma']}_{config['method']}_{name}"][width], value, rtol=RTOL, atol=0)
            if config["bias"] == "output_bias_squared":
                bias = list(map(float, moment["bias_output_squared"][width]))
            else:
                key = "bias_cap" if config["bias"] == "bias_cap_squared" else "measured_bias"
                bias = [gamma * math.fsum(map(float, row)) for row in moment[key][width]]
            radii = [scalar_radius(*values, config["alpha"]) for values in zip(mean, operator, trace, bias, strict=True)]
            whole = scalar_radius(math.fsum(mean), max(operator), math.fsum(trace), math.fsum(bias), config["alpha"])
            for b, epsilon in enumerate(report["relative_budgets"]):
                expected["mgf_rows"][index, b, width] = [value <= epsilon**2 * float(norm)
                                                         for value, norm in zip(radii, reference, strict=True)]
                expected["mgf_cohorts"][index, b, width] = whole <= epsilon**2 * reference_total
    for name in MASKS:
        if not np.array_equal(arrays[name], expected[name]):
            raise ValueError(f"Independent scalar MGF replay differs: {name}")
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory.resolve()
    directory.relative_to(ROOT / "results")
    raw = (directory / "report.json").read_bytes()
    report = json.loads(raw)
    configs = [dict(gamma=gamma, method=method, bias=bias, alpha=risk)
               for gamma, method, bias, risk in product(GAMMAS, METHODS, BIASES, (0.05, 0.01, 0.001))]
    if (report["status"] != "complete" or len(report["cases"]) != 20
            or report["bits"] != [4, 6, 8] or report["probability_denominator"] != 256
            or report["relative_budgets"] != [0.005, 0.01, 0.02, 0.05]
            or report["configurations"] != configs or report["risks"] != [0.05, 0.01, 0.001]):
        raise ValueError("Complete prespecified cases and configurations required")
    if report["four_wise_independence_sufficient"] or report["rng_implementation_validated"] or report["coefficients_finitely_certified"]:
        raise ValueError("Numerical replay does not validate RNG or finite implementation")
    table = checked_table(report["law_table"])
    first, prefix1, moments, _, manifest1 = open_input(FOLDERS[0])
    second, prefix2, receivers, receiver_hash, manifest2 = open_input(FOLDERS[1])
    if moments["reference_report_sha256"] != receiver_hash or report["input_capsules"] != {
        "moments": manifest1["capsule_sha256"], "receivers": manifest2["capsule_sha256"]
    }:
        raise ValueError("Input report ancestry changed")
    totals = {}
    try:
        for index, (output, left, right) in enumerate(zip(report["cases"], moments["cases"], receivers["cases"], strict=True)):
            if (output["index"] != index or output["network"] != left["network"]
                    or output["matrix_shape"] != left["selected_matrix_shape"]
                    or left["selected_rows"] != right["selected_rows"]
                    or output["moment_statistics_sha256"] != left["statistics_sha256"]
                    or output["receiver_statistics_sha256"] != right["statistics_sha256"]):
                raise ValueError("Case identity or source binding changed")
            arrays = audit_case({**output, "path": directory / output["statistics"]},
                                input_arrays(first, prefix1, left), input_arrays(second, prefix2, right), left, report, table)
            family = totals.setdefault(output["network"], {"cases": 0, "rows": 0})
            family["cases"] += 1
            family["rows"] += output["matrix_shape"][0]
            for name in MASKS:
                counts = arrays[name].sum(axis=-1) if name.endswith("rows") else arrays[name]
                family[name] = family.get(name, np.zeros_like(counts, dtype=np.int64)) + counts
    finally:
        first.close()
        second.close()
    actual = {family: {name: value.tolist() if isinstance(value, np.ndarray) else value for name, value in fields.items()}
              for family, fields in totals.items()}
    if actual != report["families"] or sum(f["rows"] for f in actual.values()) != 1888:
        raise ValueError("Aggregate counts or complete row coverage changed")
    old_folder = ROOT / "reports/statistics/2026-12-11-saved-headroom"
    manifest = json.loads((old_folder / "manifest.json").read_text())
    capsule = (old_folder / "evidence.zip").read_bytes()
    if sha256(capsule).hexdigest() != manifest["capsule_sha256"]:
        raise ValueError("Previous result capsule changed")
    with zipfile.ZipFile(old_folder / "evidence.zip") as archive:
        old_raw = archive.read("report.json")
    if sha256(old_raw).hexdigest() != report["previous_headroom_report_sha256"]:
        raise ValueError("Previous report identity changed")
    old = json.loads(old_raw)
    if report["previous_headroom_configurations"] != old["moment_configurations"] or report["previous_headroom_families"] != old["families"]:
        raise ValueError("Previous comparator results changed")
    for family, fields in actual.items():
        for name in ("baseline_rows", "baseline_cohorts"):
            if fields[name] != old["families"][family][name][:2]:
                raise ValueError("Previous baseline counts changed")
    result = dict(status="complete", cases=20, rows=1888,
                  mgf_row_decisions=54 * 4 * 3 * 1888, mgf_cohort_decisions=54 * 4 * 3 * 20,
                  report_sha256=sha256(raw).hexdigest(), auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  numerical_comparison_rtol=RTOL, threshold_slack=0,
                  joint_rng_or_native_or_task_guarantee_validated=False)
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
