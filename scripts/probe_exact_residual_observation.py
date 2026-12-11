"""Compare direct exact-residual observation with the retained Q/X path.

All 63 prefix diagnostics own the complete prepared 63-direction bank. The
deployable arithmetic control is fixed count63; no free prefix preparation
or post-observation choice of count is claimed. No neural model is executed.
"""

import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bounded_remote_parameters import cached_tensor, download_cases
from exact_residual_probe import bit_words, direct_squared_allowances, group_maxima, residual_format
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import reconstruct_w8
from norm_probe_sampling import candidate
from paired_probe_native import encode, guarded_counts, ordered_projection, prepare, radii
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]


def encoded_fraction(value):
    return [str(value.numerator), str(value.denominator)]


def span(values):
    return [float(np.min(values)), float(np.max(values))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, "exact_residual_probe.py",
        "paired_probe_native.py", "array_evidence_audit.py", "bounded_remote_parameters.py",
        "full_operator_geometry.py", "norm_probe_sampling.py", "bf16_probability_counts.py",
        "probe_receiver_witness_headroom.py", "probe_norm_probe_sampling.py", "experiment_evidence.py"))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    inputs, iz = capsule("2026-12-11-full-output-inputs")
    cm, cz = capsule("2026-12-11-norm-probe-sampling")
    pm, pz = capsule("2026-12-11-paired-probe-sampling")
    nm, nz = capsule("2026-12-11-paired-probe-native")
    candidates = json.loads(cz.read("report.json")); paired = json.loads(pz.read("report.json"))
    native = json.loads(nz.read("report.json"))
    assert json.loads(nz.read("audit.json"))["status"] == "passed"
    parameters = download_cases(inputs["weight_selection"], args.transient_cache)
    assert parameters == native["parameters"]
    report = dict(status="running", scope=__doc__, **provenance, cases=[], parameters=parameters,
        input_capsule_sha256=inputs["capsule_sha256"], candidate_capsule_sha256=cm["capsule_sha256"],
        paired_capsule_sha256=pm["capsule_sha256"], native_capsule_sha256=nm["capsule_sha256"],
        banks=16, seed_stream_width=127, control_labels=["legacy_qx_structured", "routed_measured_dmax", "routed_quantizer_step"],
        full_prepared_bank_paid_for_every_prefix=True, primary_fixed_count=63,
        inexact_residual_policy="Reuse authenticated legacy Q/X observation and structured allowance; no rounded D product",
        source_exactness_check="FP64 error-free TwoSum plus exact BF16 reconstruction; diagnostic, not proposed FP64 hardware",
        primary_nearest_runtime_argument="Static Sterbenz/zero case for unclipped POT nearest quantization, subject to range",
        bit_patterns_compared=True, empirical_risk_validated=False,
        device_arithmetic_or_native_norm_gate_or_final_task_or_energy_validated=False,
        cheap_acquisition_policy_implemented=False, candidate_labels=native["candidate_labels"])
    cache = {}; total_values = total_rne_values = total_direct = 0
    for spec, old, cr, nr in zip(inputs["cases"], paired["cases"], candidates["cases"], native["cases"], strict=True):
        index, wi = spec["index"], spec["weight_index"]
        x = round_bf16(np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False)).astype(float)
        if wi not in cache:
            ws = inputs["weight_selection"]["cases"][wi]
            original = cached_tensor(args.transient_cache, ws, parameters["cases"][wi], "weight")
            cache[wi] = reconstruct_w8(original.reshape(original.shape[0], -1))
        w, exponents = cache[wi]
        assert array_identity(w) == nr["fixed_weight_identity"]
        maximum, planes = nr["maximum_probes"], nr["static_signed8_planes"]
        assert maximum == 63
        rng = np.random.Generator(np.random.PCG64(1712000 + 100 * index))
        signs = 2 * rng.integers(0, 2, (16, 127, len(w)), dtype=np.int8)[:, :maximum] - 1
        coeff, _, _ = prepare(w, exponents, signs)
        digits = encode(coeff, planes)
        with np.load(io.BytesIO(nz.read(nr["statistics"])), allow_pickle=False) as a:
            prior_e = a["native_error_observations"].copy(); prior_y = a["native_reference_observations"].copy()
            prior_er = a["error_radii"][:, 1].copy(); yr = a["reference_radii"].copy()
            prior_counts = a["native_admissions"].copy(); ideal_counts = a["ideal_admissions"].copy()
        with np.load(io.BytesIO(pz.read(old["statistics"])), allow_pickle=False) as a:
            y = a["reference_output"].copy()
        with np.load(io.BytesIO(cz.read(cr["statistics"])), allow_pickle=False) as a:
            z = a["candidate_outputs"].copy()
        oy, _ = ordered_projection(x, digits, exponents)
        oy = oy.reshape(len(x), 16, maximum).transpose(1, 0, 2)
        np.testing.assert_array_equal(bit_words(oy), bit_words(prior_y))
        chosen = prior_e.copy(); bounds = np.stack((prior_er, prior_er), axis=1)
        direct_outputs, direct_modes, certificates, maxima_data, examples = [], [], [], [], []
        for mode in range(4):
            q = candidate(x, None if mode == 0 else 112000 + 100 * index + mode)
            np.testing.assert_allclose(q @ w.T, z[mode], rtol=1e-12, atol=1e-12)
            oq, _ = ordered_projection(q, digits, exponents)
            legacy = (oq - prior_y.transpose(1, 0, 2).reshape(len(x), -1)).reshape(len(x), 16, maximum).transpose(1, 0, 2)
            np.testing.assert_array_equal(bit_words(legacy), bit_words(prior_e[mode]))
            d, exact, low = residual_format(x, q)
            eligible = bool(exact.all())
            assert mode != 0 or eligible
            measured, step = group_maxima(x, d, nearest=mode == 0)
            real = ((z[mode] - y) @ signs.reshape(-1, len(w)).T).reshape(len(x), 16, maximum).transpose(1, 0, 2)
            true_norm = np.sqrt(np.square(real).sum(axis=(1, 2)))
            legacy_actual = np.sqrt(np.square(prior_e[mode].astype(float) - real).sum(axis=(1, 2)))
            if eligible:
                direct, _ = ordered_projection(d, digits, exponents)
                direct = direct.reshape(len(x), 16, maximum).transpose(1, 0, 2)
                chosen[mode] = direct
                squared = [direct_squared_allowances(v, digits, exponents, 16, maximum) for v in (measured, step)]
                bounds[mode] = np.stack([radii(v, maximum) for v in squared])
                actual_error = np.cumsum(np.square(direct.astype(float) - real).sum(axis=1), axis=-1)
                assert np.all(actual_error <= bounds[mode, 0] ** 2 * (1 + 1e-12))
                assert np.all(actual_error <= bounds[mode, 1] ** 2 * (1 + 1e-12))
                direct_outputs.append(direct); direct_modes.append(mode)
                certificates.append([[encoded_fraction(v) for v in control] for control in squared])
                maxima_data.append(np.stack((measured, step)))
                total_direct += d.size
            else:
                actual_error = np.cumsum(np.square(prior_e[mode].astype(float) - real).sum(axis=1), axis=-1)
            examples.append(dict(label=native["candidate_labels"][mode], direct_eligible=eligible,
                exact_elements=int(exact.sum()), elements=int(exact.size), exact_rows=int(exact.all(axis=1).sum()),
                fp64_tail_nonzero=int(np.count_nonzero(low)),
                legacy_arithmetic_relative=span(legacy_actual / np.maximum(true_norm, np.finfo(float).tiny)),
                chosen_arithmetic_relative=span(np.sqrt(actual_error[:, -1]) / np.maximum(true_norm, np.finfo(float).tiny)),
                chosen_step_radius_to_true_observation=span(bounds[mode, 1, :, -1] / np.maximum(true_norm, np.finfo(float).tiny))))
            total_values += d.size
            if mode == 0:
                total_rne_values += d.size
        energy = np.cumsum(np.square(chosen.astype(float)).sum(axis=2), axis=-1)
        y_energy = np.cumsum(np.square(prior_y.astype(float)).sum(axis=1), axis=-1)
        table = np.asarray(paired["calibration_tables"][str(old["union_groups"])])
        counts = guarded_counts(energy, y_energy, bounds, yr, table)
        raw_counts = counts[:, 0].copy()
        counts[:, 0] = prior_counts[:, 2]
        filename = f"case{index:02d}.npz"
        np.savez_compressed(args.output / filename, direct_error_observations=np.stack(direct_outputs),
            direct_modes=np.array(direct_modes, dtype=np.int8), group_maxima=np.stack(maxima_data),
            routed_error_radii=bounds, routed_admissions=counts, routed_no_allowance_admissions=raw_counts)
        m, k, n = old["matrix_shape"]; panels = math.ceil(n / 128)
        prep = maximum / (m if old["full_invocation_rows"] is None else old["full_invocation_rows"])
        accept = 2 / panels + math.ceil(k / 256) / math.ceil(k / 128) + prep
        reject = 1 + 2 / panels + prep
        report["cases"].append(dict(index=index, network=spec["family"], matrix_shape=old["matrix_shape"],
            full_invocation_rows=old["full_invocation_rows"], fixed_count=maximum, planes=planes,
            direct_modes=direct_modes, rational_direct_allowances=certificates, mode_examples=examples,
            fixed_full_bank_prices=dict(accepted=accept, rejected=reject, paired_reference_price=1., preparation=prep),
            primary_count63_admissions=counts[:, :, 1, 0, 2, 3, -1].tolist(),
            primary_count42_admissions=counts[:, :, 1, 0, 2, 3, 41].tolist(),
            primary_allcount_best_admissions=counts[:, :, 1, 0, 2, 3].max(axis=-1).tolist(),
            primary_allcount_bestsplit_admissions=counts[:, :, 1, 0, :, 3].max(axis=(-2, -1)).tolist(),
            prior_allcount_zero_vs_ideal_count_mismatches=int(np.count_nonzero(prior_counts[:, 0] != ideal_counts)),
            statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest()))
        print(json.dumps(dict(case=index, direct_modes=direct_modes, nearest_exact=True)), flush=True)
    report.update(status="complete", residual_values_checked=total_values,
                  nearest_residual_values_exact=total_rne_values, direct_residual_values_executed=total_direct)
    for z in (iz, cz, pz, nz):
        z.close()
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
