"""Independently replay joint projections, union budgets and preparation costs.

No paired sampling, decision or price helper is imported. Reused older audit
helpers only load authenticated bytes or reconstruct fixed source/weight words.
"""

import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from audit_norm_probe_ceiling import independent_constant
from audit_norm_probe_sampling import load, reconstruct, replay_energy, source_and_words
from audit_paired_probe_payback import lower_threshold
from bounded_remote_parameters import cached_tensor


ROOT = Path(__file__).resolve().parents[1]


def energies(y, z, seed0, seed1):
    result = np.empty((4, 1024, 127))
    reference = np.empty((2, 1024, 127))
    streams = [np.random.Generator(np.random.PCG64(s)) for s in (seed0, seed1)]
    errors = z - y
    for first in range(0, 1024, 16):
        signs = [(2 * g.integers(0, 2, (16, 127, y.shape[1]), dtype=np.int8) - 1).astype(float)
                 for g in streams]
        for coupling in range(2):
            product = (signs[coupling].reshape(-1, y.shape[1]) @ y.T).reshape(16, 127, len(y))
            reference[coupling, first:first + 16] = np.add.accumulate(np.einsum("bsm,bsm->bs", product, product), axis=1)
        for mode in range(4):
            product = (signs[0].reshape(-1, y.shape[1]) @ errors[mode].T).reshape(16, 127, len(y))
            result[mode, first:first + 16] = np.add.accumulate(np.einsum("bsm,bsm->bs", product, product), axis=1)
    return result, reference


def replay_costs(counts, shape, full_rows, table, stored_minimizers):
    m, k, n = shape
    panels = (n + 127) // 128
    planes = next(d for d in range(1, 8) if 127 * sum(256 ** i for i in range(d)) >= 127 * n)
    high = m * panels * ((k + 127) // 128)
    low = m * panels * ((k + 255) // 256)
    issue = np.arange(1, 128)
    radius = math.sqrt(math.log(2 * 975360 / .01) / 2048)
    rate = counts / 1024
    probabilities = np.stack((np.clip(rate + radius, 0, 1), rate, np.clip(rate - radius, 0, 1)), axis=-1)
    expected = np.full(counts.shape[:-1] + (5, 3, 3), np.inf)
    profiles = []
    for coupling in range(2):
        banks = coupling + 1
        resident = 2 * banks * issue * planes * k
        high_bytes = 5 * m * k + resident
        low_bytes = 3 * m * k + resident + 256 * k
        valid = ((issue * planes < 128) & (high_bytes <= 2097152) & (low_bytes <= 2097152))
        valid = valid[None, None, None] & (table[..., 0] > 0)
        # Legal Q/X operands need QV0, XV0 and (for independence) XV1.
        # The two X products share one pass only while both encoded banks fit.
        high_streams = 1 + (banks * issue * planes + 127) // 128
        for prep, uses in enumerate((None, 1, 16, 64, None if full_rows is None else full_rows // m)):
            if prep == 4 and full_rows is None:
                assert np.all(stored_minimizers[:, coupling, ..., prep, :, :] == 0)
                continue
            extra = np.zeros(127) if uses is None else banks * issue * panels * math.ceil(k / 128) / (high * uses)
            accepted = (high_streams * m * math.ceil(k / 128) + low) / high + extra
            for p, price in enumerate((1., 1.25, 1.5)):
                rejected = price + high_streams * m * math.ceil(k / 128) / high + extra
                costs = probabilities[:, coupling] * accepted[None, None, None, None, None, :, None] + (
                    1 - probabilities[:, coupling]) * rejected[None, None, None, None, None, :, None]
                costs = np.where(valid[None, :, :, :, None, :, None], costs, np.inf)
                expected[:, coupling, ..., prep, p, :] = costs.min(axis=-2)
                chosen = stored_minimizers[:, coupling, ..., prep, p, :]
                assert np.all((chosen >= 1) & (chosen <= 127))
                picked = np.take_along_axis(costs, (chosen[..., None, :] - 1).astype(int), axis=-2).squeeze(axis=-2)
                np.testing.assert_allclose(picked, costs.min(axis=-2), rtol=1e-11, atol=1e-12)
        profiles.append(dict(coupling=("shared", "independent")[coupling],
            count42_resident_bank_bf16_bytes=int(resident[41]), count42_high_arguments_bytes=int(high_bytes[41]),
            count42_low_staged_arguments_bytes=int(low_bytes[41]), prepared_bank_count=banks,
            count42_high_input_streams=int(high_streams[41])))
    return expected, profiles, high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    raw = (args.directory / "report.json").read_bytes()
    report = json.loads(raw)
    assert report["status"] == "complete" and len(report["cases"]) == 8
    assert report["counts"] == list(range(1, 128)) and report["banks"] == 1024
    assert report["saved_counts"] == [1, 8, 16, 24, 32, 42, 63, 96, 127]
    assert report["simultaneous_comparisons"] == 975360 and report["confidence_failure"] == .01
    assert report["relative_budgets"] == [.005, .01, .02, .05]
    assert report["total_risks"] == [.002, .02, .1] and report["error_risk_fractions"] == [.1, .25, .5, .75, .9]
    assert report["source_rounding_law_required"] is False and report["arithmetic_allowances"] == 0
    assert report["full_invocation_quality_observed"] is False
    for name, identity in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == identity
    inputs, iz = load("2026-12-11-full-output-inputs")
    parent_manifest, pz = load("2026-12-11-norm-probe-sampling")
    parent = json.loads(pz.read("report.json"))
    assert inputs["capsule_sha256"] == report["input_capsule_sha256"]
    assert parent_manifest["capsule_sha256"] == report["parent_capsule_sha256"]
    assert parent["parameters"] == report["parameters"]
    scope_raw = (ROOT / "reports/statistics/2026-12-11-paired-invocation-scope/capture-report.json").read_bytes()
    assert sha256(scope_raw).hexdigest() == report["invocation_report_sha256"]
    scope = json.loads(scope_raw)
    assert scope["script_sha256"] == sha256((ROOT / "scripts/sana_projection_capture.py").read_bytes()).hexdigest()
    tables = {}
    for groups in (1, 64):
        table = np.empty((2, 3, 5, 127, 2))
        for s, divisor in enumerate((1, groups)):
            for r, total in enumerate((.002, .02, .1)):
                for f, fraction in enumerate((.1, .25, .5, .75, .9)):
                    for c in range(127):
                        table[s, r, f, c] = (lower_threshold(c + 1, total * fraction / divisor),
                            independent_constant(c + 1, total * (1 - fraction) / divisor, "optimized_mgf"))
        np.testing.assert_allclose(table, report["calibration_tables"][str(groups)], rtol=1e-10, atol=1e-12)
        tables[groups] = np.asarray(report["calibration_tables"][str(groups)])
    cache, families = {}, {}
    replayed = projected = 0
    saved = np.array(report["saved_counts"]) - 1
    for record, spec, old in zip(report["cases"], inputs["cases"], parent["cases"], strict=True):
        index, wi = spec["index"], spec["weight_index"]
        assert record["index"] == old["index"] == index
        assert record["matrix_shape"] == old["matrix_shape"]
        assert record["input_statistics_sha256"] == old["statistics_sha256"]
        x = source_and_words(np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False))
        if wi not in cache:
            ws = inputs["weight_selection"]["cases"][wi]
            w = cached_tensor(args.transient_cache, ws, parent["parameters"]["cases"][wi], "weight")
            cache[wi] = reconstruct(w.reshape(w.shape[0], -1))
        w = cache[wi]
        assert sha256(w.tobytes()).hexdigest() == record["fixed_weight_identity"]["sha256"]
        y = x @ w.T
        full_rows = None
        if spec["family"] == "sana":
            assert sha256(scope_raw).hexdigest() == spec["parent_report_sha256"]
            call = next(c for c in scope["calls"] if c["arrays"] == Path(spec["parent_archive"]).name)
            assert call["arrays_sha256"] == spec["parent_archive_sha256"]
            b, k, h, width = call["input_shape"]
            assert [b, k, h, width] == [1, 2880, 32, 32]
            full_rows = b * h * width
        assert record["full_invocation_rows"] == full_rows
        groups = 1 if full_rows is None else full_rows // len(x)
        assert record["union_groups"] == groups and record["whole_call_scope_available"] == (full_rows is not None)
        assert record["shared_seed"] == 1712000 + 100 * index
        assert record["independent_seed"] == 2712000 + 100 * index
        payload = (args.directory / record["statistics"]).read_bytes()
        assert sha256(payload).hexdigest() == record["statistics_sha256"]
        with np.load(io.BytesIO(payload), allow_pickle=False) as actual, np.load(io.BytesIO(pz.read(old["statistics"])), allow_pickle=False) as prior:
            np.testing.assert_allclose(y, actual["reference_output"], rtol=1e-12, atol=1e-12)
            assert sha256(y.tobytes()).hexdigest() == record["reference_identity"]["sha256"]
            z = prior["candidate_outputs"]
            errors = np.square(z - y).sum(axis=(1, 2)); reference = float(np.square(y).sum())
            np.testing.assert_allclose(errors, prior["error_squared"], rtol=1e-11)
            np.testing.assert_allclose(errors, actual["error_squared"], rtol=1e-11)
            np.testing.assert_allclose(reference, actual["reference_squared"], rtol=1e-12)
            e, r = energies(y, z, record["shared_seed"], record["independent_seed"])
            np.testing.assert_allclose(e[:, :, saved], actual["error_probe_energies"], rtol=1e-10, atol=1e-8)
            np.testing.assert_allclose(r[:, :, saved], actual["reference_probe_energies"], rtol=1e-10, atol=1e-8)
            for prefix, values in (("error", e), ("reference", r)):
                np.testing.assert_allclose(values.mean(axis=1), actual[prefix + "_mean"], rtol=1e-10, atol=1e-8)
                np.testing.assert_allclose(values.var(axis=1), actual[prefix + "_variance"], rtol=1e-9, atol=1e-8)
            covariance = np.mean(e[:, None] * r[None], axis=2) - e.mean(axis=1)[:, None] * r.mean(axis=1)[None]
            scale = np.sqrt(e.var(axis=1)[:, None] * r.var(axis=1)[None])
            assert np.all(np.abs(covariance - actual["covariance"]) <= 1e-9 * scale + 1e-8)
            table = tables[groups]
            observed = np.empty((4, 2, 2, 3, 5, 4, 127), dtype=np.uint16)
            ratios = np.divide(e[:, None], r[None], out=np.full((4, 2, 1024, 127), np.inf), where=r[None] > 0)
            for s in range(2):
                for risk in range(3):
                    for split in range(5):
                        lower, upper = table[s, risk, split].T
                        for b, tolerance in enumerate((.005, .01, .02, .05)):
                            decisions = (ratios <= tolerance ** 2 * lower / upper) & (lower > 0)
                            observed[:, :, s, risk, split, b] = decisions.sum(axis=2)
                            if risk == 0 and split == 2 and b == 3:
                                packed = np.packbits(decisions[..., 41], axis=-1)
                                np.testing.assert_array_equal(packed, actual["primary_decision_bits"][:, :, s])
                        np.testing.assert_array_equal((e < lower * errors[:, None, None]).sum(axis=1), actual["error_upper_failures"][:, s, risk, split])
                        np.testing.assert_array_equal((r > upper * reference).sum(axis=1), actual["reference_lower_failures"][:, s, risk, split])
            np.testing.assert_array_equal(observed, actual["admissions"])
            expected, profiles, high = replay_costs(observed, old["matrix_shape"], full_rows, table, actual["minimizing_counts"])
            np.testing.assert_allclose(expected, actual["optimal_cost_intervals"], rtol=1e-10, atol=1e-12)
            assert profiles == record["native_profiles"]
            f = families.setdefault(spec["family"], dict(high=0, value=np.zeros_like(expected)))
            f["high"] += high; f["value"] += high * np.minimum(1, expected)
            replayed += observed.size
            projected += e.size + r.size
    for name, f in families.items():
        record = report["families"][name]
        payload = (args.directory / record["statistics"]).read_bytes()
        assert sha256(payload).hexdigest() == record["statistics_sha256"]
        with np.load(io.BytesIO(payload), allow_pickle=False) as actual:
            value = f["value"] / f["high"]
            np.testing.assert_allclose(value, actual["selective_percase_count_costs"], rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(value[:, :, :, 0, :, 3].min(axis=3), record["primary_best_split"], rtol=1e-10, atol=1e-12)
    assert replayed == 975360 and projected == 6242304
    result = dict(status="passed", cases=8, candidates=32, banks_per_case=1024,
        admission_counts_replayed=replayed, projection_energy_values_replayed=projected,
        calibration_constants_replayed=15240, report_sha256=sha256(raw).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Fixed-capture paired observations and paid issue proxies; not unsampled-row, native or final-task validation")
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
