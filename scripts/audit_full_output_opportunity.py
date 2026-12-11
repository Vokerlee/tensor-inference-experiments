"""Independent whole-output moments, scalar radii, masks and native cost replay."""

import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from audit_diagonal_metric_geometry import reconstruct, weight_from_bytes
from audit_full_output_moments import bf16_source, moment_arrays
from audit_saved_headroom import input_arrays, open_input
from audit_saved_mgf import checked_table, independent_profiles
from audit_saved_retirement import independently_replay_radii, scalar_regions


ROOT = Path(__file__).resolve().parents[1]


def identity(values):
    return dict(dtype=values.dtype.str, shape=list(values.shape), sha256=sha256(values.tobytes()).hexdigest())


def scalar_cost(regions, alpha, shape, slots, price):
    rows, reduction, columns = shape
    high = rows * math.ceil(columns / 128) * math.ceil(reduction / 128)
    prefix = rows * math.ceil(reduction / 256)
    accepted = rows * math.ceil((columns + slots) / 128) * math.ceil(reduction / 256)
    reject_lower = np.where(regions == 2, 0., np.where(regions == 1, 0., 1 - alpha))
    reject_upper = np.where(regions == 0, 1., np.where(regions == 1, 1., alpha))
    return tuple(accepted / high + reject * (price + prefix / high - accepted / high)
                 for reject in (reject_lower, reject_upper))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    folder = ROOT / "reports/statistics/2026-12-11-full-output-inputs"
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    report_path = args.directory / "report.json"
    report = json.loads(report_path.read_text())
    assert report["status"] == "complete" and len(report["cases"]) == 8
    assert report["input_manifest_sha256"] == sha256(manifest_path.read_bytes()).hexdigest()
    assert report["relative_budgets"] == [0.005, 0.01, 0.02, 0.05]
    assert report["risks"] == [0.05, 0.01, 0.001] and report["bits"] == [4, 6, 8]
    assert report["probe_slots"] == [24, 96] and report["pair_prices"] == [1., 1.25, 1.5]
    assert report["probability_denominator"] == 256 and report["threshold_slack"] == 0
    assert sha256((folder / "evidence.zip").read_bytes()).hexdigest() == manifest["capsule_sha256"]
    table = checked_table(report["law_table"])
    old_m = open_input(ROOT / "reports/statistics/2026-12-10-conditional-moments")
    old_r = open_input(ROOT / "reports/statistics/2026-12-10-receiver-witness")
    assert old_r[4]["capsule_sha256"] == manifest["old_receiver_capsule_sha256"]
    assert old_r[3] == manifest["old_receiver_report_sha256"]
    count_rows = count_regions = 0
    totals = {}
    with zipfile.ZipFile(folder / "evidence.zip") as inputs:
        for spec, result in zip(manifest["cases"], report["cases"], strict=True):
            index, wi = spec["index"], spec["weight_index"]
            assert result["index"] == index
            source_bytes = inputs.read(spec["source"])
            assert sha256(source_bytes).hexdigest() == manifest["members"][spec["source"]]
            source, words = bf16_source(np.load(io.BytesIO(source_bytes), allow_pickle=False))
            assert identity(source) == spec["baseline_source_identity"] == old_r[2]["cases"][index]["baseline_source_identity"]
            original = weight_from_bytes(args.transient_cache, manifest["weight_selection"]["cases"][wi], report["parameters"]["cases"][wi])
            weight, _ = reconstruct(original, result["weight_pot_exponents"])
            assert identity(weight) == result["fixed_weight_identity"]
            values, probability_hashes = moment_arrays(source, words, weight)
            assert probability_hashes == [v["sha256"] for v in result["probability_identities"]]
            matrix = weight @ weight.T
            assert math.isclose(result["gamma_gershgorin"], float(np.max(np.sum(np.abs(matrix), axis=1))), rel_tol=1e-12)
            assert math.isclose(result["gamma_spectral_numerical"], float(np.linalg.eigvalsh(matrix)[-1]), rel_tol=1e-10)
            path = args.directory / result["statistics"]
            assert sha256(path.read_bytes()).hexdigest() == result["statistics_sha256"]
            with np.load(path, allow_pickle=False) as data:
                for name, value in values.items():
                    np.testing.assert_allclose(data[name], value, rtol=1e-10, atol=0)
                sizes = np.array([min(256, source.shape[1] - k) for k in range(0, source.shape[1], 256)])
                assert sizes.tolist() == result["valid_group_sizes"]
                source_profiles = independent_profiles(values, sizes, table)
                profiles = {}
                for gamma in ("gershgorin", "spectral_numerical"):
                    for method in ("hoeffding", "hull"):
                        mean = source_profiles[method]["mean"]
                        operator = result["gamma_" + gamma] * source_profiles[method]["maximum"]
                        for name, v in dict(mean=mean, operator=operator, squared_trace=np.minimum(mean*operator, mean**2)).items():
                            profiles[f"{gamma}_{method}_{name}"] = v
                rr, cr = independently_replay_radii(values, profiles, result, report["configurations"])
                np.testing.assert_allclose(data["row_radii_squared"], rr, rtol=1e-10, atol=0)
                np.testing.assert_allclose(data["cohort_radii_squared"], cr, rtol=1e-10, atol=0)
                region_rows = scalar_regions(rr, values["reference_squared"], report["relative_budgets"])
                region_whole = scalar_regions(cr, values["reference_squared"].sum(), report["relative_budgets"])
                np.testing.assert_array_equal(data["region_rows"], region_rows)
                np.testing.assert_array_equal(data["region_cohorts"], region_whole)
                # Independently re-evaluate the earlier N128 source/moment controls.
                panel = original[:128]
                exponents = [int(math.ceil(math.log2(float(np.max(np.abs(panel[:, k:k+256]))) / 127))) for k in range(0, panel.shape[1], 256)]
                panel, _ = reconstruct(panel, exponents)
                old_values, _ = moment_arrays(source, words, panel)
                prior = input_arrays(old_m[0], old_m[1], old_m[2]["cases"][index])
                for name, v in old_values.items():
                    np.testing.assert_allclose(prior[name], v, rtol=1e-10, atol=0)
                assert result["old_n128_controls_matched"]
                family = totals.setdefault(result["network"], dict(cases=0, rows=0, high_issues=0,
                    region_rows=np.zeros((3,72,4,3), dtype=np.int64), region_cohorts=np.zeros((3,72,4,3), dtype=np.int64),
                    row_costs=np.zeros((2,3,2,72,4,3)), cohort_costs=np.zeros((2,3,2,72,4,3))))
                rows, k, n = result["selected_matrix_shape"]
                high = rows * math.ceil(n / 128) * math.ceil(k / 128)
                family["cases"] += 1
                family["rows"] += rows
                family["high_issues"] += high
                for r in range(3):
                    family["region_rows"][r] += (region_rows == r).sum(axis=-1)
                    family["region_cohorts"][r] += region_whole == r
                for s, slots in enumerate(report["probe_slots"]):
                    assert result["service_scenarios"][s]["high_issues"] == high
                    assert result["service_scenarios"][s]["accepted_low_panels"] == math.ceil((n+slots)/128)
                    for p, price in enumerate(report["pair_prices"]):
                        for c, config in enumerate(report["configurations"]):
                            for level, regions in (("row",region_rows), ("cohort",region_whole)):
                                for side, v in enumerate(scalar_cost(regions[c],config["alpha"],(rows,k,n),slots,price)):
                                    value = np.mean(v,axis=-1) if level=="row" else v
                                    np.testing.assert_allclose(data[level+"_costs"][s,p,side,c],value,rtol=1e-12,atol=1e-14)
                                    family[level+"_costs"][s,p,side,c] += high * value
                count_rows += rows
                count_regions += region_rows.size + region_whole.size
    for name, family in totals.items():
        for level in ("row", "cohort"):
            family[level+"_costs"] /= family["high_issues"]
        for field, v in family.items():
            np.testing.assert_allclose(report["families"][name][field],v,rtol=1e-12,atol=1e-14)
    assert count_rows == 352
    old_m[0].close(); old_r[0].close()
    audit = dict(status="passed", cases=8, rows=count_rows, region_decisions_replayed=count_regions,
                 old_n128_controls_reproduced=8, report_sha256=sha256(report_path.read_bytes()).hexdigest(),
                 source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                 scope="Ideal complete-output real-product source-law opportunity only; no native/task/energy guarantee")
    (args.directory / "audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit),flush=True)


if __name__ == "__main__":
    main()
