"""Exercise explicit finite paired observations on all eight saved captures.

Sixteen previously declared banks are arithmetic controls, not a new Monte
Carlo campaign. Weight-only layout bounds are fixed before those banks.
"""

import argparse
from fractions import Fraction
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bounded_remote_parameters import cached_tensor, download_cases
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import reconstruct_w8
from norm_probe_sampling import candidate
from paired_probe_native import allowances, encode, guarded_counts, ordered_projection, planes_for_bound, prepare, radii
from probe_norm_probe_sampling import capsule
from probe_receiver_witness_headroom import quantize


ROOT = Path(__file__).resolve().parents[1]


def pair(value):
    return [str(value.numerator), str(value.denominator)]


def reprice(parent_counts, shape, full_rows, planes, maximum):
    """Use the already simultaneous 1024-bank envelope, without resampling."""
    m, k, n = shape
    counts = np.arange(1, maximum + 1)
    slots = planes * counts
    memory = 3 * m * k + 2 * slots * k + 256 * k
    assert np.all(memory <= 2097152) and slots.max() < 128
    p = math.ceil(n / 128)
    extra = counts / (m if full_rows is None else full_rows)
    accept = 2 / p + math.ceil(k / 256) / math.ceil(k / 128) + extra
    reject = 1 + 2 / p + extra
    rate = parent_counts[:, 0, :, 0, :, 3, :maximum] / 1024
    delta = math.sqrt(math.log(2 * 975360 / .01) / 2048)
    probability = np.stack((np.minimum(1, rate + delta), rate, np.maximum(0, rate - delta)), axis=-1)
    values = reject[None, None, None, :, None] + (accept - reject)[None, None, None, :, None] * probability
    return np.minimum(1, values).min(axis=-2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, "paired_probe_native.py",
        "array_evidence_audit.py", "bounded_remote_parameters.py", "full_operator_geometry.py",
        "norm_probe_sampling.py", "bf16_probability_counts.py", "probe_receiver_witness_headroom.py",
        "probe_norm_probe_sampling.py", "experiment_evidence.py"))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    inputs, iz = capsule("2026-12-11-full-output-inputs")
    candidates_manifest, cz = capsule("2026-12-11-norm-probe-sampling")
    parent_manifest, pz = capsule("2026-12-11-paired-probe-sampling")
    candidates = json.loads(cz.read("report.json")); parent = json.loads(pz.read("report.json"))
    assert json.loads(pz.read("audit.json"))["status"] == "passed"
    parameters = download_cases(inputs["weight_selection"], args.transient_cache)
    assert parameters == parent["parameters"]
    report = dict(status="running", scope=__doc__, **provenance, cases=[], families={}, parameters=parameters,
        input_capsule_sha256=inputs["capsule_sha256"], candidate_capsule_sha256=candidates_manifest["capsule_sha256"],
        parent_capsule_sha256=parent_manifest["capsule_sha256"], banks=16, seed_stream_width=127,
        candidate_labels=parent["candidate_labels"], allowance_controls=["none", "generic", "exact_candidate_partials"],
        product_model="BF16 inputs and exact products, K128 sequential FP32 adds; plane/panel sequential FP32 reconstruction; FP32 subtraction",
        norm_and_calibration_model="FP64 diagnostic, not outward-certified native gate",
        device_arithmetic_equivalence_established=False, native_kernel_timing_measured=False,
        new_model_execution=False, unsampled_rows_quality_measured=False,
        empirical_risk_validated=False, exact_repricing_uses_prior_1024_bank_envelope=True)
    cache, families = {}, {}
    for spec, old, cr in zip(inputs["cases"], parent["cases"], candidates["cases"], strict=True):
        index, wi = spec["index"], spec["weight_index"]
        x = round_bf16(np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False)).astype(float)
        if wi not in cache:
            ws = inputs["weight_selection"]["cases"][wi]
            w = cached_tensor(args.transient_cache, ws, parameters["cases"][wi], "weight")
            cache[wi] = reconstruct_w8(w.reshape(w.shape[0], -1))
        w, exponents = cache[wi]
        assert array_identity(w) == old["fixed_weight_identity"]
        with np.load(io.BytesIO(pz.read(old["statistics"])), allow_pickle=False) as a:
            y = a["reference_output"].copy(); parent_counts = a["admissions"].copy()
            saved_error = a["error_probe_energies"].copy(); saved_y = a["reference_probe_energies"].copy()
        with np.load(io.BytesIO(cz.read(cr["statistics"])), allow_pickle=False) as a:
            z = a["candidate_outputs"].copy()
        np.testing.assert_allclose(x @ w.T, y, rtol=1e-12, atol=1e-12)
        seed = 1712000 + 100 * index
        stream = np.random.Generator(np.random.PCG64(seed)).integers(0, 2, (16, 127, len(w)), dtype=np.int8)
        # A weight-only bound fixes the layout before consuming current probes.
        code = np.ldexp(w, -np.repeat(exponents, 256)[:w.shape[1]]).astype(np.int32)
        column_bounds = np.abs(code.astype(np.int64)).sum(axis=0)
        bound = int(column_bounds.max())
        planes = planes_for_bound(bound)
        maximum = min(63, 127 // planes)
        signs = 2 * stream[:, :maximum] - 1
        coefficient, codes, checked_bounds = prepare(w, exponents, signs)
        np.testing.assert_array_equal(column_bounds, checked_bounds)
        digits = encode(coefficient, planes)
        observed_y, _ = ordered_projection(x, digits, exponents)
        native_y = observed_y.reshape(len(x), 16, maximum).transpose(1, 0, 2)
        exact_y = (y @ signs.reshape(-1, len(w)).T).reshape(len(x), 16, maximum).transpose(1, 0, 2)
        reference_energy = np.cumsum(np.square(native_y.astype(float)).sum(axis=1), axis=-1)
        old_y_energy = np.cumsum(np.square(exact_y).sum(axis=1), axis=-1)
        selected = [(s, j) for j, s in enumerate(parent["saved_counts"]) if s <= maximum]
        for count, j in selected:
            np.testing.assert_allclose(old_y_energy[:, count - 1], saved_y[0, :16, j], rtol=1e-10)
        error_outputs, error_energy, exact_energy = [], [], []
        e_radii, y_radii, rational, exact_checked = [], None, [], 0
        for mode in range(4):
            q = candidate(x, None if mode == 0 else 112000 + 100 * index + mode)
            np.testing.assert_allclose(q @ w.T, z[mode], rtol=1e-12, atol=1e-12)
            for first in range(0, x.shape[1], 256):
                _, exponent = quantize(x[:, first:first + 256], 8, 1)
                qcodes = np.ldexp(q[:, first:first + 256], -exponent)
                np.testing.assert_array_equal(qcodes, np.rint(qcodes))
                assert np.abs(qcodes).max() <= 127
            observed_q, count_checked = ordered_projection(q, digits, exponents, exact_partials=True)
            exact_checked += count_checked
            native_error = (observed_q - observed_y).reshape(len(x), 16, maximum).transpose(1, 0, 2)
            real_error = ((z[mode] - y) @ signs.reshape(-1, len(w)).T).reshape(len(x), 16, maximum).transpose(1, 0, 2)
            e2, y2 = allowances(x, q, digits, exponents, observed_q, observed_y, 16, maximum)
            er = np.stack([radii(v, maximum) for v in e2]); yr = radii(y2, maximum)
            measured_error = np.cumsum(np.square(native_error.astype(float) - real_error).sum(axis=1), axis=-1)
            measured_y = np.cumsum(np.square(native_y.astype(float) - exact_y).sum(axis=1), axis=-1)
            assert np.all(measured_error <= er[1] ** 2 * (1 + 1e-12))
            assert np.all(measured_y <= yr ** 2 * (1 + 1e-12))
            e_radii.append(er); y_radii = yr
            energy = np.cumsum(np.square(native_error.astype(float)).sum(axis=1), axis=-1)
            exact = np.cumsum(np.square(real_error).sum(axis=1), axis=-1)
            for count, j in selected:
                np.testing.assert_allclose(exact[:, count - 1], saved_error[mode, :16, j], rtol=1e-10)
            error_outputs.append(native_error); error_energy.append(energy); exact_energy.append(exact)
            rational.append(dict(error_entry_squared=[[pair(v) for v in a] for a in e2], reference_entry_squared=[pair(v) for v in y2]))
        e_radii = np.stack(e_radii)
        table = np.asarray(parent["calibration_tables"][str(old["union_groups"])])
        observed_counts = guarded_counts(np.stack(error_energy), reference_energy, e_radii, y_radii, table)
        ideal_counts = guarded_counts(np.stack(exact_energy), old_y_energy, e_radii * 0, y_radii * 0, table)[:, 0]
        repriced = reprice(parent_counts, old["matrix_shape"], old["full_invocation_rows"], planes, maximum)
        filename = f"case{index:02d}.npz"
        np.savez_compressed(args.output / filename, native_error_observations=np.stack(error_outputs),
            native_reference_observations=native_y, error_radii=e_radii, reference_radii=y_radii,
            native_admissions=observed_counts, ideal_admissions=ideal_counts,
            prior_exact_selective_costs=repriced, column_integer_l1=column_bounds)
        report["cases"].append(dict(index=index, network=spec["family"], matrix_shape=old["matrix_shape"],
            full_invocation_rows=old["full_invocation_rows"], union_groups=old["union_groups"], seed=seed,
            maximum_probes=maximum, weight_exponents=exponents, integer_l1_maximum=bound,
            global_signed8_planes=planes_for_bound(127 * len(w)), static_signed8_planes=planes,
            static_bf16_signed9_planes=planes_for_bound(bound, 512), exact_candidate_partials_checked=exact_checked,
            preparation_integer_bound_below_binary32_precision=True, rational_allowances=rational,
            fixed_weight_identity=array_identity(w), statistics=filename,
            statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest(),
            primary_count42_ideal=ideal_counts[:, 1, 0, 2, 3, 41].tolist() if maximum >= 42 else None,
            primary_count42_native=observed_counts[:, :, 1, 0, 2, 3, 41].tolist() if maximum >= 42 else None,
            prior_repriced_best_split=repriced.min(axis=2).tolist()))
        m, k, n = old["matrix_shape"]; high = m * math.ceil(k / 128) * math.ceil(n / 128)
        f = families.setdefault(spec["family"], dict(high=0, value=np.zeros_like(repriced)))
        f["high"] += high; f["value"] += high * repriced
        print(json.dumps(dict(case=index, planes=planes, maximum_probes=maximum, exact_partials=exact_checked)), flush=True)
    for name, f in families.items():
        report["families"][name] = dict(high_issues=f["high"], prior_exact_best_split=(f["value"] / f["high"]).min(axis=2).tolist())
    iz.close(); cz.close(); pz.close()
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
