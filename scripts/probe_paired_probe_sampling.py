"""Measure paired sign-probe admission, coupling and fully charged preparation.

Only missing reference rows are reconstructed from four existing parameter
intervals. Candidate outputs are reused verbatim. No new model is executed.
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
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import reconstruct_w8
from norm_probe_sampling import projection_energies
from paired_probe_payback import BUDGETS, ERROR_RISK_FRACTIONS, TOTAL_RISKS
from paired_probe_sampling import (
    BANKS, COMPARISONS, CONFIDENCE_FAILURE, COUPLINGS, COUNTS, PREPARATIONS,
    PRICES, SAVED_COUNTS, SCOPES, admissions, calibration_table, gate,
    joint_energies, price_minima,
)
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
SCOPE = ROOT / "reports/statistics/2026-12-11-paired-invocation-scope/capture-report.json"


def finite_list(values):
    if isinstance(values, list):
        return [finite_list(v) for v in values]
    return values if math.isfinite(values) else None


def invocation(spec, sampled_rows):
    if spec["family"] != "sana":
        return None
    raw = SCOPE.read_bytes()
    assert sha256(raw).hexdigest() == spec["parent_report_sha256"]
    report = json.loads(raw)
    producer = ROOT / "scripts/sana_projection_capture.py"
    assert sha256(producer.read_bytes()).hexdigest() == report["script_sha256"]
    matches = [c for c in report["calls"] if c["arrays"] == Path(spec["parent_archive"]).name]
    assert len(matches) == 1
    call = matches[0]
    assert call["arrays_sha256"] == spec["parent_archive_sha256"]
    assert spec["layer"] == f"transformer_blocks.{call['block']}.ff.conv_point"
    b, k, h, w = call["input_shape"]
    assert call["output_shape"] == [b, 1152, h, w] and k == 2880
    assert report["settings"]["rows_per_call"] == sampled_rows
    return b * h * w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, "paired_probe_sampling.py", "paired_probe_payback.py",
        "norm_probe_ceiling.py", "norm_probe_sampling.py", "probe_norm_probe_sampling.py",
        "bf16_probability_counts.py", "probe_receiver_witness_headroom.py",
        "bounded_remote_parameters.py", "full_operator_geometry.py", "sana_projection_capture.py",
        "array_evidence_audit.py", "experiment_evidence.py",
    ))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    inputs, iz = capsule("2026-12-11-full-output-inputs")
    parent_manifest, pz = capsule("2026-12-11-norm-probe-sampling")
    parent = json.loads(pz.read("report.json"))
    assert json.loads(pz.read("audit.json"))["status"] == "passed"
    parameters = download_cases(inputs["weight_selection"], args.transient_cache)
    assert parameters == parent["parameters"]
    tables = {n: calibration_table(n) for n in (1, 64)}
    report = dict(status="running", scope=__doc__, **provenance, cases=[], families={},
        parameters=parameters, input_capsule_sha256=inputs["capsule_sha256"],
        parent_capsule_sha256=parent_manifest["capsule_sha256"],
        invocation_report_sha256=sha256(SCOPE.read_bytes()).hexdigest(),
        counts=COUNTS, saved_counts=SAVED_COUNTS, banks=BANKS, probe_batch=16,
        couplings=COUPLINGS, risk_scopes=SCOPES, total_risks=TOTAL_RISKS,
        error_risk_fractions=ERROR_RISK_FRACTIONS, relative_budgets=BUDGETS,
        preparations=PREPARATIONS, paired_prices=PRICES,
        calibration_tables={str(n): t.tolist() for n, t in tables.items()},
        simultaneous_comparisons=COMPARISONS, confidence_failure=CONFIDENCE_FAILURE,
        candidate_labels=parent["candidate_labels"], source_rounding_law_required=False,
        arithmetic_allowances=0, full_invocation_quality_observed=False,
        native_arithmetic_or_task_or_energy_validated=False,
        weight_load_conversion_fill_drain_cost_paid=False,
        runtime_acquisition_oracle_implemented=False,
        within_call_reuse_requires_fixed_input_and_candidate_before_bank=True,
        temporal_reuse_causal_validity_established=False)
    cache, families = {}, {}
    saved = np.asarray(SAVED_COUNTS) - 1
    for spec, old in zip(inputs["cases"], parent["cases"], strict=True):
        index, wi = spec["index"], spec["weight_index"]
        assert old["index"] == index
        x = round_bf16(np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False)).astype(np.float64)
        assert array_identity(x) == spec["baseline_source_identity"]
        if wi not in cache:
            ws = inputs["weight_selection"]["cases"][wi]
            w = cached_tensor(args.transient_cache, ws, parameters["cases"][wi], "weight")
            cache[wi] = reconstruct_w8(w.reshape(w.shape[0], -1))[0]
        w = cache[wi]
        assert array_identity(w) == old["fixed_weight_identity"]
        y = x @ w.T
        with np.load(io.BytesIO(pz.read(old["statistics"])), allow_pickle=False) as a:
            z = a["candidate_outputs"].copy()
            reference = float(np.square(y).sum())
            np.testing.assert_allclose(reference, a["reference_squared"], rtol=1e-12)
            errors = np.square(z - y).sum(axis=(1, 2))
            np.testing.assert_allclose(errors, a["error_squared"], rtol=1e-11)
            compatibility = projection_energies(z[0], 912000 + 100 * index, banks=16)
            np.testing.assert_allclose(compatibility, a["probe_energies"][0, :16], rtol=1e-11, atol=1e-10)
        seed0, seed1 = 1712000 + 100 * index, 2712000 + 100 * index
        e, r = joint_energies(y, z, seed0, seed1)
        full_rows = invocation(spec, len(x))
        groups = 1 if full_rows is None else full_rows // len(x)
        table = tables[groups]
        counts = admissions(e, r, table)
        costs, minimizers, profiles = price_minima(counts, old["matrix_shape"], full_rows, table)
        error_failures = np.empty((4, 2, 3, 5, 127), dtype=np.uint16)
        reference_failures = np.empty((2, 2, 3, 5, 127), dtype=np.uint16)
        for scope in range(2):
            for risk in range(3):
                for split in range(5):
                    lower, upper = table[scope, risk, split].T
                    error_failures[:, scope, risk, split] = (e < errors[:, None, None] * lower).sum(axis=1)
                    reference_failures[:, scope, risk, split] = (r > reference * upper).sum(axis=1)
        covariance = np.mean((e[:, None] - e.mean(axis=1)[:, None, None]) *
                             (r[None] - r.mean(axis=1)[None, :, None]), axis=2)
        primary_bits = np.packbits(gate(e[:, None, None, :, 41], r[None, :, None, :, 41],
                                       table[:, 0, 2, 41, 0][None, None, :, None],
                                       table[:, 0, 2, 41, 1][None, None, :, None], .05), axis=-1)
        filename = f"case{index:02d}.npz"
        np.savez_compressed(args.output / filename, reference_output=y,
            error_probe_energies=e[:, :, saved], reference_probe_energies=r[:, :, saved],
            error_mean=e.mean(axis=1), error_variance=e.var(axis=1),
            reference_mean=r.mean(axis=1), reference_variance=r.var(axis=1), covariance=covariance,
            error_squared=errors, reference_squared=reference, admissions=counts,
            error_upper_failures=error_failures, reference_lower_failures=reference_failures,
            optimal_cost_intervals=costs, minimizing_counts=minimizers,
            primary_decision_bits=primary_bits)
        examples = []
        for mode, label in enumerate(parent["candidate_labels"]):
            examples.append(dict(label=label, relative_error=float(np.sqrt(errors[mode] / reference)),
                count42_equal_split_admissions=counts[mode, :, :, 0, 2, 3, 41].tolist(),
                best_split_costs=finite_list(costs[mode, :, :, 0, :, 3].min(axis=2).tolist())))
        report["cases"].append(dict(index=index, network=spec["family"], layer=spec["layer"],
            matrix_shape=old["matrix_shape"], full_invocation_rows=full_rows, union_groups=groups,
            whole_call_scope_available=full_rows is not None, shared_seed=seed0, independent_seed=seed1,
            reference_identity=array_identity(y), fixed_weight_identity=array_identity(w),
            input_statistics_sha256=old["statistics_sha256"], primary_examples=examples,
            native_profiles=profiles, statistics=filename,
            statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest()))
        rows, k, n = old["matrix_shape"]
        high = rows * math.ceil(k / 128) * math.ceil(n / 128)
        f = families.setdefault(spec["family"], dict(high=0, selective=np.zeros_like(costs)))
        f["high"] += high
        f["selective"] += high * np.minimum(1, costs)
        print(json.dumps(dict(case=index, candidates=4, banks=1024, full_rows=full_rows,
                              all_count_admissions=int(counts.size))), flush=True)
    for name, f in families.items():
        value = f["selective"] / f["high"]
        filename = name + "-family.npz"
        np.savez_compressed(args.output / filename, selective_percase_count_costs=value)
        report["families"][name] = dict(high_issues=f["high"], statistics=filename,
            statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest(),
            primary_best_split=value[:, :, :, 0, :, 3].min(axis=3).tolist(),
            acquisition_rule="Offline per-case count oracle; common split optimized separately per endpoint")
    iz.close(); pz.close()
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
