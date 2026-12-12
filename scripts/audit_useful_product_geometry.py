"""Independent byte decoding and rational Gram elimination of source-key fits."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "2026-12-11-full-output-inputs": "a299aaf859d1815cb171db6e3f75cf2ef9929805d1cd0ed5e66b55644fddd3a5",
    "2026-12-12-coupled-ingress-opportunity": "6988af6524c80457c99f8dc2c5d55338ac7ffd95fb8ed82e608fffcaedaaf5c0",
    "2026-12-12-forward-pair-certificate": "495c0271ca022b033f0cd7bd437156e79ff5c3ae3e69ef77f1f436d94f69776b",
}


def open_capsule(name):
    folder = ROOT / "reports/statistics" / name
    manifest = json.loads((folder / "manifest.json").read_text())
    raw = (folder / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"] == PARENTS[name]
    archive = zipfile.ZipFile(io.BytesIO(raw))
    assert set(archive.namelist()) == set(manifest["members"])
    assert all(sha256(archive.read(k)).hexdigest() == v for k, v in manifest["members"].items())
    return manifest, archive


def dot(left, right):
    assert len(left) == len(right)
    return sum(a * b for a, b in zip(left, right, strict=True))


def gram_projection(energy, gram, inner):
    """Independent elimination; last coefficient/pivot remain in source units."""
    matrix = [list(map(F, row)) for row in gram]
    rhs = list(map(F, inner))
    remainder, coefficient, last_pivot = F(energy), F(), F()
    for i in range(len(rhs)):
        pivot = matrix[i][i]
        assert pivot >= 0
        if not pivot:
            assert rhs[i] == 0 and all(matrix[i][j] == 0 for j in range(i, len(rhs)))
            if i == len(rhs) - 1:
                coefficient = last_pivot = F()
            continue
        remainder -= rhs[i] * rhs[i] / pivot
        if i == len(rhs) - 1:
            coefficient, last_pivot = rhs[i] / pivot, pivot
        for j in range(i + 1, len(rhs)):
            rhs[j] -= matrix[j][i] * rhs[i] / pivot
            for h in range(i + 1, len(rhs)):
                matrix[j][h] -= matrix[j][i] * matrix[i][h] / pivot
    assert remainder >= 0
    return remainder, coefficient, last_pivot


def source_terms(payload, shape):
    terms, identity = [], bytearray()
    for (word,) in struct.iter_unpack("<I", payload):
        assert word & 0x7F800000 != 0x7F800000
        rounded = ((word + 0x7FFF + ((word >> 16) & 1)) >> 16) & 65535
        exp, fraction = (rounded >> 7) & 255, rounded & 127
        assert exp != 255
        identity.extend(struct.pack("<d", struct.unpack("<f", struct.pack("<I", rounded << 16))[0]))
        terms.append(((-1 if rounded & 0x8000 else 1) * ((128 if exp else 0) + fraction),
                      (exp if exp else 1) - 134))
    return terms, dict(dtype="<f8", shape=list(shape), sha256=sha256(identity).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    raw = (args.directory / "report.json").read_bytes()
    report = json.loads(raw)
    assert report["status"] == "complete" and report["parents"] == PARENTS
    assert report["bits"] == [4, 6, 8] and report["lags"] == [1, 8, 128]
    assert report["budgets"] == ["1/200", "1/100", "1/50", "1/20"]
    for flag in ("exact_cache_values_and_correction_are_unpaid", "denominator_is_offline_true_output_norm",
                 "lag_is_selected_row_scenario_not_measured_latency"):
        assert report[flag] is True
    assert report["native_policy_or_final_network_or_energy_validated"] is False
    for name, digest in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    inputs, iz = open_capsule("2026-12-11-full-output-inputs")
    _, cz = open_capsule("2026-12-12-coupled-ingress-opportunity")
    _, fz = open_capsule("2026-12-12-forward-pair-certificate")
    coupled, forward = [json.loads(z.read("report.json")) for z in (cz, fz)]
    assert coupled["status"] == forward["status"] == "complete"
    assert len(report["cases"]) == len(inputs["cases"]) == len(coupled["cases"]) == len(forward["cases"]) == 8
    count = candidate_count = 0
    for case, spec, old, scalar in zip(report["cases"], inputs["cases"], coupled["cases"], forward["cases"], strict=True):
        assert case["index"] == spec["index"] == old["index"] == scalar["index"]
        assert case["shape"] == old["shape"] == scalar["shape"]
        assert case["fixed_weight_identity"] == old["fixed_weight_identity"] == scalar["fixed_weight_identity"]
        assert case["family"] == old["family"]
        assert case["selected_rows"] == spec["selected_rows"]
        m, k, n = case["shape"]
        source = np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False)
        assert source.shape == (m, k) and source.dtype == np.dtype("<f4")
        terms, identity = source_terms(source.tobytes(), (m, k))
        assert case["source_identity"] == spec["baseline_source_identity"] == identity
        payload = cz.read(old["statistics"])
        assert sha256(payload).hexdigest() == old["statistics_sha256"]
        with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
            grids = arrays["source_exponents"].tolist()
        unit = min([exponent for value, exponent in terms if value] +
                   [int(exponent) for table in grids for row in table for exponent in row])
        assert case["unit_exponent"] == unit
        physical_unit = F(2) ** (2 * unit)
        flat = [value * 2 ** (exponent - unit) if value else 0 for value, exponent in terms]
        x = [flat[i * k:(i + 1) * k] for i in range(m)]
        gamma = min(F(scalar["trace"]), F(scalar["gamma_conditional_upper"]))
        assert case["gamma_conditional_upper"] == str(gamma)
        assert len(case["readouts"]) == 3
        for bi, readout in enumerate(case["readouts"]):
            bits = report["bits"][bi]
            assert readout["bits"] == bits and len(readout["rows"]) == m
            q = []
            for i, original in enumerate(x):
                row = []
                for start in range(0, k, 256):
                    exponent = int(grids[bi][i][start // 256])
                    assert -160 <= exponent <= 128
                    step = 2 ** (exponent - unit)
                    maximum = max(abs(v) for v in original[start:start + 256])
                    qmax = 2 ** (bits - 1) - 1
                    assert (maximum == 0 and exponent == 0) or qmax * step < 2 * maximum <= 2 * qmax * step
                    for value in original[start:start + 256]:
                        code = round(F(value, step))
                        assert abs(code) <= qmax
                        row.append(code * step)
                q.append(row)
            sums = list(map(sum, q))
            norms = [dot(row, row) for row in q]
            gates = [dict(budget=b, raw=0, current=0, affine=0,
                          scenarios=[dict(lag=lag, latest=0, best=0) for lag in report["lags"]]) for b in report["budgets"]]
            improved = {str(lag): dict(latest=0, best=0) for lag in report["lags"]}
            for i, saved in enumerate(readout["rows"]):
                assert saved["row"] == i and len(saved["candidates"]) == i
                e = [a - b for a, b in zip(q[i], x[i], strict=True)]
                ee, eq, se = dot(e, e), dot(e, q[i]), sum(e)
                assert str(ee * physical_unit) == scalar["readouts"][bi]["rows"][i]["residual_norm_squared"]
                matrix = [[k, sums[i]], [sums[i], norms[i]]]
                inner = [se, eq]
                baseline = dict(raw=F(ee), current=gram_projection(ee, [[norms[i]]], [eq])[0],
                                affine=gram_projection(ee, matrix, inner)[0])
                assert 0 <= baseline["affine"] <= baseline["current"] <= baseline["raw"]
                baseline = {key: value * physical_unit for key, value in baseline.items()}
                assert all(saved[key + "_squared"] == str(value) for key, value in baseline.items())
                energies = []
                for j, candidate in enumerate(saved["candidates"]):
                    qv, ev = dot(q[i], q[j]), dot(e, q[j])
                    gram = [matrix[0] + [sums[j]], matrix[1] + [qv], [sums[j], qv, norms[j]]]
                    energy, coefficient, pivot = gram_projection(ee, gram, inner + [ev])
                    energy *= physical_unit
                    assert candidate == dict(key=j, residual_squared=str(energy), coefficient=str(coefficient),
                                             key_remainder_squared=str(pivot * physical_unit))
                    assert energy <= baseline["affine"]
                    energies.append(energy)
                    candidate_count += 1
                scenarios = []
                for lag in report["lags"]:
                    keys = list(range(max(0, i - lag + 1)))
                    latest, best = (keys[-1], min(keys, key=lambda j: (energies[j], j))) if keys else (None, None)
                    selection = dict(lag=lag, latest_key=latest, best_key=best,
                                     latest=str(baseline["affine"] if latest is None else energies[latest]),
                                     best=str(baseline["affine"] if best is None else energies[best]))
                    for kind in ("latest", "best"):
                        improved[str(lag)][kind] += F(selection[kind]) < baseline["affine"]
                    scenarios.append(selection)
                assert saved["scenarios"] == scenarios
                reference = F(scalar["readouts"][bi]["rows"][i]["reference_squared_numerical"])
                assert saved["reference_squared_numerical"] == str(reference)
                for gate in gates:
                    threshold = F(gate["budget"]) ** 2 * reference
                    for key, value in baseline.items():
                        gate[key] += gamma * value <= threshold
                    for selection, target in zip(scenarios, gate["scenarios"], strict=True):
                        for kind in ("latest", "best"):
                            target[kind] += gamma * F(selection[kind]) <= threshold
                count += 1
            assert readout["gates"] == gates and readout["improved"] == improved
    assert count == report["row_bit_cases"] == 1056 and report["source_rows"] == 352
    assert candidate_count == report["extra_key_candidates"] and report["case_count"] == 8
    audit = dict(status="passed", cases=8, source_rows=352, row_bit_cases=count,
                 extra_key_candidates=candidate_count, parents=PARENTS,
                 report_sha256=sha256(raw).hexdigest(), auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                 scope="Exact source-key fits only; no native outputs, availability, task quality or energy proof")
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)
    for archive in (iz, cz, fz):
        archive.close()


if __name__ == "__main__":
    main()
