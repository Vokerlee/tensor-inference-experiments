"""Independent exact forward replay; no producer/core imports or receiving GEMM."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from math import isqrt
from pathlib import Path
import struct
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "2026-12-11-full-output-inputs": "a299aaf859d1815cb171db6e3f75cf2ef9929805d1cd0ed5e66b55644fddd3a5",
    "2026-12-12-coupled-ingress-opportunity": "6988af6524c80457c99f8dc2c5d55338ac7ffd95fb8ed82e608fffcaedaaf5c0",
    "2026-12-11-full-output-opportunity": "1db07c365e8271a5b3dd93cb0b253b82e29b4a2dab35b1643775e6f04cf52182",
}


def power(exponent):
    return F(2) ** exponent


def open_capsule(name):
    folder = ROOT / "reports/statistics" / name
    manifest = json.loads((folder / "manifest.json").read_text())
    raw = (folder / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"] == PARENTS[name]
    archive = zipfile.ZipFile(io.BytesIO(raw))
    assert set(archive.namelist()) == set(manifest["members"])
    assert all(sha256(archive.read(k)).hexdigest() == v for k, v in manifest["members"].items())
    return manifest, archive


def fingerprint(values):
    return sha256("\n".join(str(x) for x in values).encode()).hexdigest()


def decode_source(payload, shape):
    """Keep floating sign bits for identity; rationals separately model values."""
    values, binary64 = [], bytearray()
    for (word,) in struct.iter_unpack("<I", payload):
        assert word & 0x7F800000 != 0x7F800000
        bf = ((word + 32767 + ((word >> 16) & 1)) >> 16) & 65535
        exp, mantissa = (bf >> 7) & 255, bf & 127
        assert exp != 255
        encoded = struct.unpack("<f", struct.pack("<I", bf << 16))[0]
        binary64.extend(struct.pack("<d", encoded))
        value = F((-1 if bf & 32768 else 1) * (mantissa + (128 if exp else 0))) * power((exp if exp else 1) - 134)
        values.append(value)
    return values, dict(dtype="<f8", shape=list(shape), sha256=sha256(binary64).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    raw_report = (args.directory / "report.json").read_bytes()
    report = json.loads(raw_report)
    assert report["status"] == "complete" and report["parents"] == PARENTS
    assert report["class_scope"] == "Fixed adjacent pairs; positive-weight triangle/Cauchy composition"
    assert report["native_policy_or_final_network_or_energy_validated"] is False
    assert report["denominator_is_offline_true_output_norm"] is True
    assert report["bits"] == [4, 6, 8] and report["budgets"] == ["1/200", "1/100", "1/50", "1/20"]
    for name, digest in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    inputs, iz = open_capsule("2026-12-11-full-output-inputs")
    _, cz = open_capsule("2026-12-12-coupled-ingress-opportunity")
    _, fz = open_capsule("2026-12-11-full-output-opportunity")
    coupled, full = [json.loads(z.read("report.json")) for z in (cz, fz)]
    assert coupled["status"] == full["status"] == "complete"
    assert len(report["cases"]) == len(inputs["cases"]) == len(coupled["cases"]) == len(full["cases"]) == 8
    count = roots = 0
    for case, spec, old, scalar in zip(report["cases"], inputs["cases"], coupled["cases"], full["cases"], strict=True):
        assert case["index"] == spec["index"] == old["index"] == scalar["index"]
        assert case["shape"] == old["shape"] == scalar["selected_matrix_shape"]
        assert case["family"] == old["family"]
        assert case["fixed_weight_identity"] == old["fixed_weight_identity"] == scalar["fixed_weight_identity"]
        m, k, n = case["shape"]
        assert case["pairs_per_row"] == k // 2 and k % 2 == 0
        source_bytes = iz.read(spec["source"])
        assert sha256(source_bytes).hexdigest() == inputs["members"][spec["source"]]
        source = np.load(io.BytesIO(source_bytes), allow_pickle=False)
        assert source.dtype == np.dtype("<f4") and source.shape == (m, k)
        values, expected_identity = decode_source(source.tobytes(), (m, k))
        assert case["source_identity"] == spec["baseline_source_identity"] == expected_identity
        raw_pair, raw_full = cz.read(old["statistics"]), fz.read(scalar["statistics"])
        assert sha256(raw_pair).hexdigest() == old["statistics_sha256"]
        assert sha256(raw_full).hexdigest() == scalar["statistics_sha256"]
        with np.load(io.BytesIO(raw_pair), allow_pickle=False) as arrays:
            grams = arrays["gram_codes"].tolist()
            w_exponents = list(map(int, arrays["pair_weight_exponents"]))
            x_exponents = arrays["source_exponents"].tolist()
            measured = arrays["rne_squared"].tolist()
        with np.load(io.BytesIO(raw_full), allow_pickle=False) as arrays:
            reference = arrays["reference_squared"].tolist()
        assert len(grams) == len(w_exponents) == k // 2
        assert all(0 <= a <= n * 127 ** 2 and 0 <= b <= n * 127 ** 2 and c * c <= a * b for a, b, c in grams)
        trace = sum((F(a + b) * power(2 * e) for (a, b, _), e in zip(grams, w_exponents, strict=True)), F())
        assert 2 * min(w_exponents) >= -1022
        assert k * n * 127 ** 2 * power(2 * max(w_exponents)) < power(1022)
        unit = power(-53)
        assert max(n, 2 * k) * unit < F(1, 2)
        dot = 2 * k * unit / (1 - 2 * k * unit)
        row_sum = n * unit / (1 - n * unit)
        gamma = F(scalar["gamma_gershgorin"]) / (1 - row_sum) + n * dot * trace
        spectral = F(scalar["gamma_spectral_numerical"])
        assert case["trace"] == str(trace) and case["gamma_conditional_upper"] == str(gamma)
        assert case["gamma_spectral_numerical"] == str(spectral)
        assert len(case["readouts"]) == 3
        for bi, readout in enumerate(case["readouts"]):
            bits = report["bits"][bi]
            assert readout["bits"] == bits and len(readout["rows"]) == m
            counters = dict(excluded=0, possible=0, unresolved=0, below_spectral_numerical=0)
            gates = [dict(budget=b, strong=0, combined=0, measured_rne=0) for b in report["budgets"]]
            for row, saved in enumerate(readout["rows"]):
                assert saved["row"] == row
                x = values[row * k:(row + 1) * k]
                errors = []
                for start in range(0, k, 256):
                    exponent = int(x_exponents[bi][row][start // 256])
                    assert -160 <= exponent <= 128
                    scale = power(exponent)
                    qmax = 2 ** (bits - 1) - 1
                    maximum = max(abs(v) for v in x[start:start + 256])
                    assert (maximum == 0 and exponent == 0) or qmax * scale / 2 < maximum <= qmax * scale
                    for value in x[start:start + 256]:
                        code = round(value / scale)
                        assert abs(code) <= qmax
                        errors.append(code * scale - value)
                energies = []
                for j, ((a, b, c), exponent) in enumerate(zip(grams, w_exponents, strict=True)):
                    first, second = errors[2 * j:2 * j + 2]
                    multiplier = power(2 * exponent)
                    energy = first * (a * multiplier * first + c * multiplier * second)
                    energy += second * (c * multiplier * first + b * multiplier * second)
                    assert energy >= 0
                    energies.append(energy)
                assert saved["residual_sha256"] == fingerprint(errors)
                assert saved["pair_energy_sha256"] == fingerprint(energies)
                step = int(saved["root_step"])
                if max(energies) == 0:
                    assert step == 0
                else:
                    assert power(128) <= max(energies) / power(2 * step) < power(130)
                lo = hi = 0
                for energy in energies:
                    scaled = energy / power(2 * step)
                    root = isqrt(scaled.numerator // scaled.denominator)
                    assert root * root * scaled.denominator <= scaled.numerator < (root + 1) ** 2 * scaled.denominator
                    lo += root
                    hi += root + (root * root * scaled.denominator < scaled.numerator)
                lower, upper = F(lo * lo) * power(2 * step), F(hi * hi) * power(2 * step)
                assert saved["pair_bound_lower"] == str(lower) and saved["pair_bound_upper"] == str(upper)
                norm = sum((v * v for v in errors), F())
                strong = min(gamma, trace) * norm
                assert saved["residual_norm_squared"] == str(norm) and saved["strong_bound"] == str(strong)
                classification = "excluded" if lower >= strong else "possible" if upper < strong else "unresolved"
                assert saved["classification"] == classification
                counters[classification] += 1
                counters["below_spectral_numerical"] += upper < spectral * norm
                ref, actual = F(reference[row]), F(measured[bi][row])
                assert saved["reference_squared_numerical"] == str(ref)
                assert saved["measured_rne_squared_numerical"] == str(actual)
                for gate in gates:
                    threshold = F(gate["budget"]) ** 2 * ref
                    gate["strong"] += strong <= threshold
                    gate["combined"] += min(strong, upper) <= threshold
                    gate["measured_rne"] += actual <= threshold
                count += 1
                roots += len(energies)
            assert all(readout[key] == value for key, value in counters.items())
            assert readout["gates"] == gates
    iz.close()
    cz.close()
    fz.close()
    assert count == report["row_bit_cases"] == 1056 and report["source_rows"] == 352 and report["case_count"] == 8
    audit = dict(status="passed", cases=8, source_rows=352, row_bit_cases=count,
                 exact_pair_energy_and_root_checks=roots, parents=PARENTS,
                 report_sha256=sha256(raw_report).hexdigest(),
                 auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                 scope="Whole forward receiver, fixed pair/Cauchy class; offline norm oracle and conditional IEEE formation model")
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
