"""Whole logical output control using old captured rows and matched full W8.

An ideal early exact candidate norm is an unpaid opportunity oracle. Regions
bracket that oracle's acceptance only, not a deployed finite sketch. All extra
products here are offline research references, never proposed live GEMMs.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bernoulli_mgf import law_table
from bounded_remote_parameters import cached_tensor, download_cases
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import reconstruct_w8
from full_output_opportunity import (
    BITS, BUDGETS, RISKS, SLOTS, PRICES, CONFIGURATIONS, costs, evaluate, prefix_service,
)
from probe_receiver_witness_headroom import prepare, quantize
from saved_headroom_data import Capsule, MOMENTS, RECEIVERS, MOMENT_FIELDS


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "reports/statistics/2026-12-11-full-output-inputs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, "full_output_opportunity.py", "bounded_remote_parameters.py",
        "full_operator_geometry.py", "probe_conditional_moment_headroom.py",
        "probe_receiver_witness_headroom.py", "probe_saved_retirement.py",
        "retirement_headroom.py", "bernoulli_mgf.py", "saved_headroom_metrics.py",
        "saved_headroom_data.py", "experiment_evidence.py", "array_evidence_audit.py",
        "receiver_witness_inputs.py", "frozen_affine9_sources.py", "pinned_receiver_inputs.py",
        "bounded_bf16_parameters.py",
    ))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    specification = json.loads((INPUT / "manifest.json").read_text())
    if sha256((INPUT / "evidence.zip").read_bytes()).hexdigest() != specification["capsule_sha256"]:
        raise ValueError("Captured source capsule changed")
    payload = download_cases(specification["weight_selection"], args.transient_cache)
    variance, proxy, hull = law_table()
    report = dict(status="running", scope=__doc__, **provenance, cases=[], families={},
                  bits=BITS, relative_budgets=BUDGETS, risks=RISKS,
                  configurations=CONFIGURATIONS, probe_slots=SLOTS, pair_prices=PRICES,
                  probability_denominator=256, threshold_slack=0,
                  source_capsule_sha256=specification["capsule_sha256"], parameters=payload,
                  input_manifest_sha256=sha256((INPUT / "manifest.json").read_bytes()).hexdigest(),
                  law_table=dict(variance=variance.tolist(), proxy=proxy.tolist(), upper_hull=hull.tolist()),
                  ideal_early_exact_candidate_norm_is_an_unpaid_oracle=True,
                  actual_probe_acceptance_or_native_task_energy_validated=False,
                  joint_full_independent_mgf_law_required=True,
                  additional_finite_kernel_error_allowance=0,
                  zero_kernel_allowance_is_an_optimistic_prescreen=True)
    save_report(args.output / "report.json", report)
    cache = {}
    with Capsule(RECEIVERS) as old_receivers, Capsule(MOMENTS) as old_moments, zipfile.ZipFile(INPUT / "evidence.zip") as inputs:
        assert old_receivers.manifest["capsule_sha256"] == specification["old_receiver_capsule_sha256"]
        for case in specification["cases"]:
            index, windex = case["index"], case["weight_index"]
            raw = inputs.read(case["source"])
            assert sha256(raw).hexdigest() == specification["members"][case["source"]]
            source = np.load(io.BytesIO(raw), allow_pickle=False)
            assert source.dtype == np.dtype("<f4") and np.isfinite(source).all()
            x = round_bf16(source).astype(np.float64)
            assert array_identity(x) == case["baseline_source_identity"]
            if windex not in cache:
                spec = specification["weight_selection"]["cases"][windex]
                matrix = cached_tensor(args.transient_cache, spec, payload["cases"][windex], "weight")
                matrix = matrix.reshape(matrix.shape[0], -1)
                cache[windex] = matrix, reconstruct_w8(matrix)
            original, (weight, exponents) = cache[windex]
            # Reproduce the earlier N128 control using its OWN original scale domain.
            partial, _, _, _, _ = prepare(original[:128])
            old = old_receivers.report["cases"][index]
            assert array_identity(partial) == old["fixed_weight_identity"]
            control_metadata, control = evaluate(x, partial)
            saved = old_moments.arrays(old_moments.report["cases"][index], MOMENT_FIELDS)
            for key, value in saved.items():
                if key != "rne_error_squared":
                    np.testing.assert_allclose(control[key], value, rtol=1e-10, atol=0)
            metadata, arrays = evaluate(x, weight)
            rne = []
            for bits in BITS:
                candidate = np.concatenate([quantize(x[:, k:k+256], bits, 1)[0]
                                            for k in range(0, x.shape[1], 256)], axis=1)
                np.testing.assert_allclose(np.square((candidate - x) @ partial.T).sum(axis=1),
                                           saved["rne_error_squared"][BITS.index(bits)], rtol=1e-10, atol=0)
                rne.append(np.square((candidate - x) @ weight.T).sum(axis=1))
            arrays["rne_error_squared"] = np.stack(rne)
            arrays.update(costs(arrays, metadata["selected_matrix_shape"]))
            filename = f"case{index:02d}.npz"
            np.savez_compressed(args.output / filename, **arrays)
            record = dict(index=index, network=case["family"], layer=case["layer"],
                          **metadata, weight_pot_exponents=exponents,
                          source_baseline_identity=array_identity(x), fixed_weight_identity=array_identity(weight),
                          old_n128_controls_matched=True,
                          service_scenarios=[prefix_service(metadata["selected_matrix_shape"], b) for b in SLOTS],
                          statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest())
            report["cases"].append(record)
            fields = report["families"].setdefault(case["family"], dict(cases=0, rows=0, high_issues=0,
                region_rows=np.zeros((3,72,4,3), dtype=np.int64), region_cohorts=np.zeros((3,72,4,3), dtype=np.int64),
                row_costs=np.zeros((2,3,2,72,4,3)), cohort_costs=np.zeros((2,3,2,72,4,3))))
            high = record["service_scenarios"][0]["high_issues"]
            fields["cases"] += 1; fields["rows"] += len(x); fields["high_issues"] += high
            for region in range(3):
                fields["region_rows"][region] += (arrays["region_rows"] == region).sum(axis=-1)
                fields["region_cohorts"][region] += arrays["region_cohorts"] == region
            for level in ("row", "cohort"):
                fields[level + "_costs"] += high * arrays[level + "_costs"]
            print(json.dumps(dict(case=index, shape=metadata["selected_matrix_shape"], old_controls=True)), flush=True)
    for fields in report["families"].values():
        for level in ("row", "cohort"):
            fields[level + "_costs"] /= fields["high_issues"]
        for key, value in list(fields.items()):
            if isinstance(value, np.ndarray): fields[key] = value.tolist()
    report["status"] = "complete"
    save_report(args.output / "report.json", report)
    print("Complete output opportunity: 8 cases, 352 rows; old N128 controls reproduced", flush=True)


if __name__ == "__main__":
    main()
