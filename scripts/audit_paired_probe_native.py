"""Independent ordered-add, integer-layout and rational-envelope replay.

No native producer/model/policy helper is imported. Older audit routines only
authenticate bytes and reconstruct quantized operands independently.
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
from bounded_remote_parameters import cached_tensor


ROOT = Path(__file__).resolve().parents[1]


def ordered(values, digits, exponents, *, exact=False):
    planes, lanes, reduction = digits.shape
    output = np.zeros((lanes, len(values)), dtype=np.float32)
    checked = 0
    for first in range(0, reduction, 128):
        last = min(first + 128, reduction)
        for plane in range(planes):
            partial = np.zeros_like(output)
            for k in range(first, last):
                # Reverse orientation and explicitly round each FP64 sum.
                product = digits[plane, :, k, None].astype(float) * values[None, :, k]
                partial = (partial.astype(float) + product).astype(np.float32)
            if exact:
                expected = digits[plane, :, first:last].astype(float) @ values[:, first:last].T
                np.testing.assert_array_equal(partial.astype(float), expected)
                checked += partial.size
            scaled = np.ldexp(partial.astype(float), exponents[first // 256] + 8 * plane)
            np.testing.assert_array_equal(scaled, scaled.astype(np.float32))
            output = (output.astype(float) + scaled).astype(np.float32)
    return output.T, checked


def squared_bounds(x, q, digits, exponents, oq, oy, banks, probes):
    d, _, k = digits.shape
    depth = ((k + 127) // 128) * d
    gx, gq = F(128 + depth, 2 ** 24 - 128 - depth), F(depth, 2 ** 24 - depth)
    mag = sum(abs(digits[h].astype(np.int64)) * 256 ** h for h in range(d)).reshape(banks, probes, k)
    y = oy.T.reshape(banks, probes, len(x)); z = oq.T.reshape(banks, probes, len(x))
    all_y, all_e = [], [[], []]
    for bank in range(banks):
        ey = F(0); ee = [F(0), F(0)]
        for row in range(len(x)):
            ax = aq = F(0)
            for first in range(0, k, 256):
                last = min(first + 256, k)
                bound = int(mag[bank, :, first:last].max())
                a = F(2) ** exponents[first // 256] * bound * (last - first)
                ax += a * F(float(abs(x[row, first:last]).max()))
                aq += a * F(float(abs(q[row, first:last]).max()))
            subtraction = (F(float(abs(z[bank, :, row]).max())) + F(float(abs(y[bank, :, row]).max()))) / 2 ** 24
            ey += (gx * ax) ** 2
            ee[0] += (gx * (ax + aq) + subtraction) ** 2
            ee[1] += (gx * ax + gq * aq + subtraction) ** 2
        all_y.append(ey)
        for variant in range(2):
            all_e[variant].append(ee[variant])
    return all_e, all_y


def check_radii(squared, actual):
    for bank, value in enumerate(squared):
        for c, radius in enumerate(actual[bank]):
            target = (c + 1) * value
            difference = F(float(radius)) ** 2 - target
            assert difference >= 0
            assert difference <= max(target, F(1)) * F(1, 10 ** 12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    raw = (args.directory / "report.json").read_bytes(); report = json.loads(raw)
    assert report["status"] == "complete" and len(report["cases"]) == 8
    assert report["banks"] == 16 and report["seed_stream_width"] == 127
    assert report["device_arithmetic_equivalence_established"] is False and report["empirical_risk_validated"] is False
    for name, identity in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == identity
    inputs, iz = load("2026-12-11-full-output-inputs")
    cm, cz = load("2026-12-11-norm-probe-sampling")
    pm, pz = load("2026-12-11-paired-probe-sampling")
    parent = json.loads(pz.read("report.json")); candidates = json.loads(cz.read("report.json"))
    assert inputs["capsule_sha256"] == report["input_capsule_sha256"]
    assert cm["capsule_sha256"] == report["candidate_capsule_sha256"]
    assert pm["capsule_sha256"] == report["parent_capsule_sha256"]
    assert parent["parameters"] == report["parameters"]
    cache, families = {}, {}
    total_outputs = total_partials = total_decisions = witnesses = 0
    for record, spec, old, cr in zip(report["cases"], inputs["cases"], parent["cases"], candidates["cases"], strict=True):
        index, wi = spec["index"], spec["weight_index"]
        assert record["index"] == old["index"] == index
        x = source_and_words(np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False))
        if wi not in cache:
            ws = inputs["weight_selection"]["cases"][wi]
            original = cached_tensor(args.transient_cache, ws, parent["parameters"]["cases"][wi], "weight")
            cache[wi] = reconstruct(original.reshape(original.shape[0], -1))
        w = cache[wi]; exponents = record["weight_exponents"]
        assert sha256(w.tobytes()).hexdigest() == record["fixed_weight_identity"]["sha256"]
        lookup = np.repeat(exponents, 256)[:w.shape[1]]
        code = np.ldexp(w, -lookup).astype(np.int64)
        np.testing.assert_array_equal(np.ldexp(code.astype(float), lookup), w)
        assert np.abs(code).max() <= 127
        bounds = np.abs(code).sum(axis=0); bound = int(bounds.max())
        planes = next(d for d in range(1, 9) if 127 * sum(256 ** h for h in range(d)) >= bound)
        assert planes == record["static_signed8_planes"] and bound == record["integer_l1_maximum"]
        assert record["global_signed8_planes"] == next(d for d in range(1, 9) if 127 * sum(256 ** h for h in range(d)) >= 127 * len(w))
        assert record["static_bf16_signed9_planes"] == next(d for d in range(1, 9) if 255 * sum(512 ** h for h in range(d)) >= bound)
        maximum = min(63, 127 // planes); assert record["maximum_probes"] == maximum
        assert record["seed"] == 1712000 + 100 * index
        rng = np.random.Generator(np.random.PCG64(record["seed"]))
        r = 2 * rng.integers(0, 2, (16, 127, len(w)), dtype=np.int8)[:, :maximum] - 1
        flat = r.reshape(-1, len(w))
        coefficient = (flat.astype(float) @ code.astype(float)).astype(np.int64)
        for lane in (0, maximum - 1, maximum, 16 * maximum - 1):
            for k in sorted(set((0, 127, 128, 255, 256, w.shape[1] - 1))):
                assert int(coefficient[lane, k]) == sum(int(a) * int(b) for a, b in zip(flat[lane], code[:, k], strict=True))
                witnesses += 1
        remaining = coefficient.copy(); digits = []
        for _ in range(planes):
            raw_digit = remaining & 255
            digits.append(np.where(raw_digit >= 128, raw_digit - 256, raw_digit).astype(np.int16))
            remaining = (remaining >> 8) + (raw_digit >= 128)
        assert not np.any(remaining); digits = np.stack(digits)
        oy, _ = ordered(x, digits, exponents)
        native_y = oy.T.reshape(16, maximum, len(x)).transpose(0, 2, 1)
        payload = (args.directory / record["statistics"]).read_bytes()
        assert sha256(payload).hexdigest() == record["statistics_sha256"]
        with np.load(io.BytesIO(payload), allow_pickle=False) as actual, np.load(io.BytesIO(pz.read(old["statistics"])), allow_pickle=False) as prior, np.load(io.BytesIO(cz.read(cr["statistics"])), allow_pickle=False) as cdata:
            np.testing.assert_array_equal(bounds, actual["column_integer_l1"])
            np.testing.assert_array_equal(native_y, actual["native_reference_observations"])
            y = prior["reference_output"]; z = cdata["candidate_outputs"]
            exact_y = (flat.astype(float) @ y.T).reshape(16, maximum, len(x)).transpose(0, 2, 1)
            reference_energy = np.cumsum(np.square(native_y.astype(float)).sum(axis=1), axis=-1)
            ideal_y_energy = np.cumsum(np.square(exact_y).sum(axis=1), axis=-1)
            e_energy, ideal_e = [], []; partials = 0
            for mode in range(4):
                q = reconstruct(x, None if mode == 0 else 112000 + 100 * index + mode, source=True)
                np.testing.assert_allclose(q @ w.T, z[mode], rtol=1e-12, atol=1e-12)
                oq, checked = ordered(q, digits, exponents, exact=True); partials += checked
                e = (oq - oy).astype(np.float32).T.reshape(16, maximum, len(x)).transpose(0, 2, 1)
                np.testing.assert_array_equal(e, actual["native_error_observations"][mode])
                real = (flat.astype(float) @ (z[mode] - y).T).reshape(16, maximum, len(x)).transpose(0, 2, 1)
                ee, yy = squared_bounds(x, q, digits, exponents, oq, oy, 16, maximum)
                rational = record["rational_allowances"][mode]
                assert ee == [[F(int(a), int(b)) for a, b in v] for v in rational["error_entry_squared"]]
                assert yy == [F(int(a), int(b)) for a, b in rational["reference_entry_squared"]]
                check_radii(yy, actual["reference_radii"])
                for v in range(2):
                    check_radii(ee[v], actual["error_radii"][mode, v])
                measured = np.cumsum(np.square(e.astype(float) - real).sum(axis=1), axis=-1)
                assert np.all(measured <= actual["error_radii"][mode, 1] ** 2 * (1 + 1e-12))
                e_energy.append(np.cumsum(np.square(e.astype(float)).sum(axis=1), axis=-1))
                ideal_e.append(np.cumsum(np.square(real).sum(axis=1), axis=-1))
            assert partials == record["exact_candidate_partials_checked"]
            table = np.asarray(parent["calibration_tables"][str(old["union_groups"])])
            e_energy, ideal_e = np.stack(e_energy), np.stack(ideal_e)
            decisions = np.empty_like(actual["native_admissions"])
            ideal_counts = np.empty_like(actual["ideal_admissions"])
            for scope in range(2):
                for risk in range(3):
                    for split in range(5):
                        minus, plus = table[scope, risk, split, :maximum].T
                        for b, tolerance in enumerate((.005, .01, .02, .05)):
                            ideal = (ideal_e * plus <= tolerance ** 2 * ideal_y_energy * minus) & (ideal_y_energy > 0) & (minus > 0)
                            ideal_counts[:, scope, risk, split, b] = ideal.sum(axis=1)
                            for control in range(3):
                                re = 0. if control == 0 else actual["error_radii"][:, control - 1]
                                ry = 0. if control == 0 else actual["reference_radii"]
                                a = (np.sqrt(e_energy) + re) / np.sqrt(plus)
                                # Rearranged positive-denominator comparison.
                                threshold = tolerance * np.maximum(0, np.sqrt(reference_energy) - ry) * np.sqrt(minus) / plus
                                accepted = (a <= threshold) & (np.sqrt(reference_energy) > ry) & (minus > 0)
                                decisions[:, control, scope, risk, split, b] = accepted.sum(axis=1)
            np.testing.assert_array_equal(ideal_counts, actual["ideal_admissions"])
            np.testing.assert_array_equal(decisions, actual["native_admissions"])
            m, k, n = old["matrix_shape"]; counts = np.arange(1, maximum + 1)
            rates = prior["admissions"][:, 0, :, 0, :, 3, :maximum] / 1024
            margin = math.sqrt(math.log(195072000) / 2048)
            cost = []
            extra = counts / (m if old["full_invocation_rows"] is None else old["full_invocation_rows"])
            a = 2 / math.ceil(n / 128) + math.ceil(k / 256) / math.ceil(k / 128) + extra
            reject = 1 + 2 / math.ceil(n / 128) + extra
            for probability in (np.clip(rates + margin, 0, 1), rates, np.clip(rates - margin, 0, 1)):
                cost.append(np.minimum(1, probability * a + (1 - probability) * reject).min(axis=-1))
            repriced = np.stack(cost, axis=-1)
            np.testing.assert_allclose(repriced, actual["prior_exact_selective_costs"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(repriced.min(axis=2), record["prior_repriced_best_split"], rtol=1e-12)
            high = m * math.ceil(k / 128) * math.ceil(n / 128)
            f = families.setdefault(spec["family"], dict(high=0, value=np.zeros_like(repriced)))
            f["high"] += high; f["value"] += high * repriced
            total_partials += partials; total_outputs += actual["native_error_observations"].size + native_y.size
            total_decisions += decisions.size
    for name, f in families.items():
        np.testing.assert_allclose((f["value"] / f["high"]).min(axis=2), report["families"][name]["prior_exact_best_split"], rtol=1e-12)
    result = dict(status="passed", cases=8, candidates=32, arithmetic_banks_per_case=16,
        exact_candidate_partials_replayed=total_partials, native_output_values_replayed=total_outputs,
        admission_counts_replayed=total_decisions, explicit_integer_coefficient_witnesses=witnesses,
        report_sha256=sha256(raw).hexdigest(), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Specified IEEE model, rational projection allowances and static layout controls; not native-device/FP64 gate/task/energy certification")
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
