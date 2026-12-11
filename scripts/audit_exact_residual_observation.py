"""Independent exact-dyadic residual and native bit-pattern replay.

BF16 integer units decide representability without TwoSum or the producer
predicate. Older independent audit interpreters replay ordered arithmetic and
derive single-observation bounds; no new residual policy helper is imported.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from audit_norm_probe_sampling import load, reconstruct, source_and_words
from audit_paired_probe_native import check_radii, ordered, squared_bounds
from bounded_remote_parameters import cached_tensor


ROOT = Path(__file__).resolve().parents[1]


def words(values):
    assert values.dtype == np.float32
    return np.ascontiguousarray(values).view(np.uint32)


def units(word):
    field = (word >> 7) & 255
    mantissa = (word & 127) + (128 if field else 0)
    magnitude = mantissa << max(0, field - 1)
    return -magnitude if word & 32768 else magnitude


def exact_format(x, q):
    xwords = (x.astype(np.float32).view(np.uint32) >> 16).ravel()
    qwords = (q.astype(np.float32).view(np.uint32) >> 16).ravel()
    mask = np.empty(x.size, dtype=bool)
    tail = 0
    high = q - x
    for j, (a, b) in enumerate(zip(xwords, qwords, strict=True)):
        value = units(int(b)) - units(int(a))
        magnitude = abs(value)
        shift = max(0, magnitude.bit_length() - 8)
        mask[j] = shift <= 253 and (magnitude >> shift) << shift == magnitude
        tail += int(math.ldexp(float(high.ravel()[j]), 133)) != value
    return high, mask.reshape(x.shape), tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    raw = (args.directory / "report.json").read_bytes(); report = json.loads(raw)
    assert report["status"] == "complete" and len(report["cases"]) == 8
    assert report["banks"] == 16 and report["primary_fixed_count"] == 63
    assert report["full_prepared_bank_paid_for_every_prefix"] is True
    assert report["bit_patterns_compared"] is True and report["empirical_risk_validated"] is False
    for name, identity in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == identity
    im, iz = load("2026-12-11-full-output-inputs")
    cm, cz = load("2026-12-11-norm-probe-sampling")
    pm, pz = load("2026-12-11-paired-probe-sampling")
    nm, nz = load("2026-12-11-paired-probe-native")
    assert [im["capsule_sha256"], cm["capsule_sha256"], pm["capsule_sha256"], nm["capsule_sha256"]] == [report[k] for k in ("input_capsule_sha256", "candidate_capsule_sha256", "paired_capsule_sha256", "native_capsule_sha256")]
    candidates = json.loads(cz.read("report.json")); paired = json.loads(pz.read("report.json")); native = json.loads(nz.read("report.json"))
    assert report["parameters"] == native["parameters"]
    cache = {}; total_values = nearest_values = direct_values = output_words = admissions = 0
    for record, spec, old, cr, nr in zip(report["cases"], im["cases"], paired["cases"], candidates["cases"], native["cases"], strict=True):
        index, wi = spec["index"], spec["weight_index"]
        assert record["index"] == old["index"] == index
        x = source_and_words(np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False))
        if wi not in cache:
            ws = im["weight_selection"]["cases"][wi]
            original = cached_tensor(args.transient_cache, ws, native["parameters"]["cases"][wi], "weight")
            cache[wi] = reconstruct(original.reshape(original.shape[0], -1))
        w = cache[wi]; exponents = nr["weight_exponents"]
        code = np.ldexp(w, -np.repeat(exponents, 256)[:w.shape[1]]).astype(np.int64)
        rng = np.random.Generator(np.random.PCG64(1712000 + 100 * index))
        r = 2 * rng.integers(0, 2, (16, 127, len(w)), dtype=np.int8)[:, :63] - 1
        flat = r.reshape(-1, len(w))
        coefficient = (flat.astype(float) @ code.astype(float)).astype(np.int64)
        remain = coefficient.copy(); digit_list = []
        for _ in range(nr["static_signed8_planes"]):
            digit = remain & 255
            digit_list.append(np.where(digit >= 128, digit - 256, digit).astype(np.int16))
            remain = (remain >> 8) + (digit >= 128)
        assert not np.any(remain); digits = np.stack(digit_list)
        oy, _ = ordered(x, digits, exponents)
        native_y = oy.T.reshape(16, 63, len(x)).transpose(0, 2, 1)
        payload = (args.directory / record["statistics"]).read_bytes()
        assert sha256(payload).hexdigest() == record["statistics_sha256"]
        with np.load(io.BytesIO(payload), allow_pickle=False) as actual, np.load(io.BytesIO(nz.read(nr["statistics"])), allow_pickle=False) as prior, np.load(io.BytesIO(pz.read(old["statistics"])), allow_pickle=False) as original, np.load(io.BytesIO(cz.read(cr["statistics"])), allow_pickle=False) as cdata:
            np.testing.assert_array_equal(words(native_y), words(prior["native_reference_observations"]))
            output_words += native_y.size
            chosen = prior["native_error_observations"].copy()
            bounds = np.stack((prior["error_radii"][:, 1], prior["error_radii"][:, 1]), axis=1)
            direct_index = 0
            for mode in range(4):
                q = reconstruct(x, None if mode == 0 else 112000 + 100 * index + mode, source=True)
                oq, _ = ordered(q, digits, exponents)
                legacy = (oq - oy).astype(np.float32).T.reshape(16, 63, len(x)).transpose(0, 2, 1)
                np.testing.assert_array_equal(words(legacy), words(prior["native_error_observations"][mode]))
                output_words += legacy.size
                d, exact, tails = exact_format(x, q)
                example = record["mode_examples"][mode]
                eligible = bool(exact.all())
                assert eligible == example["direct_eligible"]
                assert example["exact_elements"] == int(exact.sum()) and example["elements"] == exact.size
                assert example["exact_rows"] == int(exact.all(axis=1).sum()) and example["fp64_tail_nonzero"] == tails
                assert mode != 0 or eligible
                if eligible:
                    assert record["direct_modes"][direct_index] == mode
                    observed, _ = ordered(d, digits, exponents)
                    observed = observed.T.reshape(16, 63, len(x)).transpose(0, 2, 1)
                    np.testing.assert_array_equal(words(observed), words(actual["direct_error_observations"][direct_index]))
                    output_words += observed.size
                    chosen[mode] = observed
                    maxima = np.array([np.max(abs(d[:, first:first + 256]), axis=1) for first in range(0, x.shape[1], 256)]).T
                    steps = np.empty_like(maxima)
                    for g, first in enumerate(range(0, x.shape[1], 256)):
                        for row, maximum in enumerate(np.max(abs(x[:, first:first + 256]), axis=1)):
                            steps[row, g] = 0 if maximum == 0 else 2. ** math.ceil(math.log2(float(maximum) / 127)) * (.5 if mode == 0 else 1.)
                    np.testing.assert_array_equal(np.stack((maxima, steps)), actual["group_maxima"][direct_index])
                    for control, values in enumerate((d, np.repeat(steps, 256, axis=1)[:, :x.shape[1]])):
                        # The older independent single-observation bound reads
                        # source group maxima; no residual-policy code reused.
                        _, yy = squared_bounds(values, values, digits, exponents, observed.transpose(1, 0, 2).reshape(len(x), -1), observed.transpose(1, 0, 2).reshape(len(x), -1), 16, 63)
                        certificates = [F(int(a), int(b)) for a, b in record["rational_direct_allowances"][direct_index][control]]
                        assert yy == certificates
                        check_radii(yy, actual["routed_error_radii"][mode, control])
                    bounds[mode] = actual["routed_error_radii"][mode]
                    direct_index += 1; direct_values += d.size
                else:
                    np.testing.assert_array_equal(bounds[mode], actual["routed_error_radii"][mode])
                total_values += d.size
                nearest_values += d.size if mode == 0 else 0
            assert direct_index == len(record["direct_modes"])
            table = np.asarray(paired["calibration_tables"][str(old["union_groups"])])
            energy = np.cumsum(np.square(chosen.astype(float)).sum(axis=2), axis=-1)
            reference = np.cumsum(np.square(native_y.astype(float)).sum(axis=1), axis=-1)
            expected = np.empty_like(actual["routed_admissions"])
            raw_counts = np.empty_like(actual["routed_no_allowance_admissions"])
            expected[:, 0] = prior["native_admissions"][:, 2]
            for scope in range(2):
                for risk in range(3):
                    for split in range(5):
                        lower, upper = table[scope, risk, split, :63].T
                        for b, tolerance in enumerate((.005, .01, .02, .05)):
                            for control in range(3):
                                re = 0. if control == 0 else bounds[:, control - 1]
                                ry = 0. if control == 0 else prior["reference_radii"]
                                lhs = (np.sqrt(energy) + re) / np.sqrt(upper)
                                rhs = tolerance * np.maximum(0, np.sqrt(reference) - ry) * np.sqrt(lower) / upper
                                decision = (lhs <= rhs) & (np.sqrt(reference) > ry) & (lower > 0)
                                if control == 0:
                                    raw_counts[:, scope, risk, split, b] = decision.sum(axis=1)
                                else:
                                    expected[:, control, scope, risk, split, b] = decision.sum(axis=1)
            np.testing.assert_array_equal(expected, actual["routed_admissions"])
            np.testing.assert_array_equal(raw_counts, actual["routed_no_allowance_admissions"])
            for key, values in (("primary_count63_admissions", expected[:, :, 1, 0, 2, 3, -1]), ("primary_count42_admissions", expected[:, :, 1, 0, 2, 3, 41]), ("primary_allcount_best_admissions", expected[:, :, 1, 0, 2, 3].max(axis=-1)), ("primary_allcount_bestsplit_admissions", expected[:, :, 1, 0, :, 3].max(axis=(-2, -1)))):
                np.testing.assert_array_equal(values, record[key])
            assert record["prior_allcount_zero_vs_ideal_count_mismatches"] == int(np.count_nonzero(prior["native_admissions"][:, 0] != prior["ideal_admissions"]))
            m, k, n = old["matrix_shape"]; prep = 63 / (m if old["full_invocation_rows"] is None else old["full_invocation_rows"])
            assert record["fixed_full_bank_prices"]["preparation"] == prep
            assert math.isclose(record["fixed_full_bank_prices"]["accepted"], 2 / math.ceil(n / 128) + math.ceil(k / 256) / math.ceil(k / 128) + prep, rel_tol=1e-12)
            assert math.isclose(record["fixed_full_bank_prices"]["rejected"], 1 + 2 / math.ceil(n / 128) + prep, rel_tol=1e-12)
            admissions += expected.size
    assert total_values == report["residual_values_checked"] and nearest_values == report["nearest_residual_values_exact"]
    assert direct_values == report["direct_residual_values_executed"]
    result = dict(status="passed", cases=8, candidates=32, residual_values_checked=total_values,
        nearest_residual_values_exact=nearest_values, direct_residual_values_executed=direct_values,
        native_output_words_compared=output_words, routed_admission_counts_replayed=admissions,
        report_sha256=sha256(raw).hexdigest(), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Exact integer-unit format checks and native-model uint32 outputs; not device equivalence, rare-risk or final-task/energy validation")
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
