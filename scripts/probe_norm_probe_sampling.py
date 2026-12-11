"""Sample actual conditional norm observations on eight existing source captures.

Offline full candidate products serve only research evaluation. No new neural
inference is run, and no candidate/probe bank is selected after current probes.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bounded_remote_parameters import cached_tensor, download_cases
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import reconstruct_w8
from norm_probe_ceiling import CALIBRATIONS, LAYOUTS, PRICES, PROBE_RISKS, prefix_prices, slots_for
from norm_probe_sampling import (
    BANKS, BUDGETS, COMPARISONS, CONFIDENCE_FAILURE, COUNTS, LABELS,
    candidate, confidence_interval, projection_energies,
)


ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "reports/statistics"


def capsule(name):
    directory = STATS / name
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = (directory / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"]
    archive = zipfile.ZipFile(io.BytesIO(raw))
    assert set(archive.namelist()) == set(manifest["members"])
    assert all(sha256(archive.read(n)).hexdigest() == h for n,h in manifest["members"].items())
    return manifest, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, "norm_probe_sampling.py", "norm_probe_ceiling.py",
        "bf16_probability_counts.py", "probe_receiver_witness_headroom.py",
        "bounded_remote_parameters.py", "full_operator_geometry.py",
        "array_evidence_audit.py", "experiment_evidence.py",
    ))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    inputs, source_archive = capsule("2026-12-11-full-output-inputs")
    prior_manifest, prior_archive = capsule("2026-12-11-full-output-opportunity")
    ceiling_manifest, ceiling_archive = capsule("2026-12-11-norm-probe-ceiling")
    prior = json.loads(prior_archive.read("report.json"))
    ceilings = json.loads(ceiling_archive.read("report.json"))
    assert json.loads(ceiling_archive.read("audit.json"))["status"] == "passed"
    config = prior["configurations"].index(dict(gamma="spectral_numerical", bias="bias_cap_squared",
                                               alpha=.001, method="portfolio"))
    calibration = np.asarray(ceilings["calibration_constants"])[:, :, np.asarray(COUNTS) - 1]
    parameters = download_cases(inputs["weight_selection"], args.transient_cache)
    report = dict(status="running", scope=__doc__, **provenance, cases=[], families={},
        input_capsule_sha256=inputs["capsule_sha256"], prior_capsule_sha256=prior_manifest["capsule_sha256"],
        ceiling_capsule_sha256=ceiling_manifest["capsule_sha256"], parameters=parameters,
        counts=COUNTS, banks=BANKS, candidate_labels=LABELS, budgets=BUDGETS,
        calibrations=CALIBRATIONS, probe_risks=PROBE_RISKS, layouts=LAYOUTS, pair_prices=PRICES,
        source_configuration=prior["configurations"][config], calibration_constants=calibration.tolist(),
        confidence_failure=CONFIDENCE_FAILURE, simultaneous_comparisons=COMPARISONS,
        generator="NumPy PCG64; diagnostic pseudorandom trials, not native RNG certification",
        probe_batch=16, rne_source_certificate=False, sampled_source_draws_per_case=3,
        source_risk_empirically_validated=False, native_or_final_task_or_energy_validated=False,
        actual_runtime_extra_gemm_proposed=False)
    cache, families = {}, {}
    for spec in inputs["cases"]:
        index, wi = spec["index"], spec["weight_index"]
        values = np.load(io.BytesIO(source_archive.read(spec["source"])), allow_pickle=False)
        x = round_bf16(values).astype(np.float64)
        assert array_identity(x) == spec["baseline_source_identity"]
        if wi not in cache:
            ws = inputs["weight_selection"]["cases"][wi]
            w = cached_tensor(args.transient_cache, ws, parameters["cases"][wi], "weight")
            cache[wi] = reconstruct_w8(w.reshape(w.shape[0], -1))[0]
        w = cache[wi]
        assert array_identity(w) == prior["cases"][index]["fixed_weight_identity"]
        y = x @ w.T
        with np.load(io.BytesIO(prior_archive.read(prior["cases"][index]["statistics"]))) as old:
            np.testing.assert_allclose(np.square(y).sum(axis=1), old["reference_squared"], rtol=1e-12)
            radius = float(old["cohort_radii_squared"][config, 2])
            old_rne = old["rne_error_squared"][2].copy()
        outputs, energies, seeds, error_squared = [], [], [], []
        for mode, label in enumerate(LABELS):
            source_seed = None if mode == 0 else 112000 + index * 100 + mode
            probe_seed = 912000 + index * 100 + mode
            q = candidate(x, source_seed)
            z = q @ w.T
            error = np.square(z - y).sum()
            if mode == 0:
                np.testing.assert_allclose(np.square((q - x) @ w.T).sum(axis=1), old_rne, rtol=1e-11)
            outputs.append(z); error_squared.append(error)
            energies.append(projection_energies(z, probe_seed))
            seeds.append(dict(label=label, source_seed=source_seed, probe_seed=probe_seed))
        outputs, energies = np.stack(outputs), np.stack(energies)
        output_squared = np.square(outputs).sum(axis=(1, 2))
        threshold = radius * calibration[:, :, None, :] * ((1 + np.asarray(BUDGETS)) /
                    np.asarray(BUDGETS))[None, None, :, None]**2
        admitted = (energies[:, :, None, None, None, :] >= threshold[None, None]).sum(axis=1)
        low, high = confidence_interval(admitted, BANKS)
        failures = (energies[:, :, None, None, :] >
                    output_squared[:, None, None, None, None] * calibration[None, None]).sum(axis=1)
        valid = np.array([[slots_for(w.shape[0], s, layout) < 128 for s in COUNTS] for layout in LAYOUTS])
        # Last axis is simultaneous lower, empirical point, simultaneous upper cost.
        cost = np.full((4, 2, 3, 2, 3, 2, len(COUNTS), 3), np.nan)
        for layout, name in enumerate(LAYOUTS):
            for count, s in enumerate(COUNTS):
                if not valid[layout, count]:
                    continue
                for price, p in enumerate(PRICES):
                    accepted, rejected, demand = prefix_prices([len(x), x.shape[1], len(w)], slots_for(len(w), s, name), p)
                    for side, rates in enumerate((high, admitted / BANKS, low)):
                        cost[:, layout, price, :, :, :, count, side] = rejected + (accepted - rejected) * rates[..., count]
        filename = f"case{index:02d}.npz"
        np.savez_compressed(args.output / filename, candidate_outputs=outputs, probe_energies=energies,
            admissions=admitted, admission_ci_lower=low, admission_ci_upper=high, probe_failures=failures,
            error_squared=error_squared, output_squared=output_squared, reference_squared=np.square(y).sum(),
            radius_squared=radius, valid_plans=valid, cost_intervals=cost)
        examples = []
        for mode, label in enumerate(LABELS):
            examples.append(dict(label=label, probes=42, coefficient_slots=slots_for(len(w),42,LAYOUTS[1]),
                admitted=int(admitted[mode,1,2,1,5]), rate=float(admitted[mode,1,2,1,5]/BANKS),
                rate_interval=[float(low[mode,1,2,1,5]),float(high[mode,1,2,1,5])],
                encoded_cost_interval=cost[mode,1,0,1,2,1,5].tolist(),
                relative_error=float(np.sqrt(error_squared[mode]/np.square(y).sum()))))
        report["cases"].append(dict(index=index, network=spec["family"], layer=spec["layer"],
            matrix_shape=[len(x),x.shape[1],len(w)], seeds=seeds, primary_examples=examples,
            fixed_weight_identity=array_identity(w), statistics=filename,
            statistics_sha256=sha256((args.output/filename).read_bytes()).hexdigest()))
        family = families.setdefault(spec["family"], dict(high=0, always=np.zeros_like(cost), selective=np.zeros_like(cost)))
        family["high"] += demand
        family["always"] += demand * cost
        family["selective"] += demand * np.minimum(1,cost)
        print(json.dumps(dict(case=index, candidates=4, banks_per_candidate=BANKS)),flush=True)
    for name, group in families.items():
        filename = name + "-family.npz"
        np.savez_compressed(args.output/filename, always_cost_intervals=group["always"]/group["high"],
                            selective_cost_intervals=group["selective"]/group["high"])
        report["families"][name] = dict(high_issues=group["high"], statistics=filename,
            statistics_sha256=sha256((args.output/filename).read_bytes()).hexdigest(),
            primary_always=(group["always"]/group["high"])[:,1,0,1,2,1,5].tolist(),
            primary_selective=(group["selective"]/group["high"])[:,1,0,1,2,1,5].tolist())
    for archive in (source_archive, prior_archive, ceiling_archive):
        archive.close()
    report["status"] = "complete"
    save_report(args.output/"report.json", report)


if __name__ == "__main__":
    main()
