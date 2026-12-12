"""Source-only one-key correction ceiling; no new weights or receiving products."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from experiment_evidence import save_report, source_provenance
from useful_product_geometry import bf16_term, nearest_code, fit_baseline, fit_extra, select_key


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "2026-12-11-full-output-inputs": "a299aaf859d1815cb171db6e3f75cf2ef9929805d1cd0ed5e66b55644fddd3a5",
    "2026-12-12-coupled-ingress-opportunity": "6988af6524c80457c99f8dc2c5d55338ac7ffd95fb8ed82e608fffcaedaaf5c0",
    "2026-12-12-forward-pair-certificate": "495c0271ca022b033f0cd7bd437156e79ff5c3ae3e69ef77f1f436d94f69776b",
}
BITS = (4, 6, 8)
LAGS = (1, 8, 128)
BUDGETS = (F(1, 200), F(1, 100), F(1, 50), F(1, 20))


def capsule(name):
    folder = ROOT / "reports/statistics" / name
    manifest = json.loads((folder / "manifest.json").read_text())
    raw = (folder / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"] == PARENTS[name]
    archive = zipfile.ZipFile(io.BytesIO(raw))
    assert set(archive.namelist()) == set(manifest["members"])
    assert all(sha256(archive.read(k)).hexdigest() == v for k, v in manifest["members"].items())
    return manifest, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", scope=__doc__,
                  **source_provenance(ROOT, (Path(__file__).name, "useful_product_geometry.py",
                                            "array_evidence_audit.py", "experiment_evidence.py")),
                  parents=PARENTS, bits=list(BITS), lags=list(LAGS),
                  budgets=list(map(str, BUDGETS)), cases=[],
                  exact_cache_values_and_correction_are_unpaid=True,
                  denominator_is_offline_true_output_norm=True,
                  lag_is_selected_row_scenario_not_measured_latency=True,
                  native_policy_or_final_network_or_energy_validated=False)
    save_report(args.output / "report.json", report)
    inputs, iz = capsule("2026-12-11-full-output-inputs")
    _, cz = capsule("2026-12-12-coupled-ingress-opportunity")
    _, fz = capsule("2026-12-12-forward-pair-certificate")
    coupled, forward = [json.loads(z.read("report.json")) for z in (cz, fz)]
    assert coupled["status"] == forward["status"] == "complete"
    assert len(inputs["cases"]) == len(coupled["cases"]) == len(forward["cases"]) == 8
    count = candidates_count = 0
    for spec, old, scalar in zip(inputs["cases"], coupled["cases"], forward["cases"], strict=True):
        assert spec["index"] == old["index"] == scalar["index"]
        assert old["shape"] == scalar["shape"]
        assert old["fixed_weight_identity"] == scalar["fixed_weight_identity"]
        m, k, n = old["shape"]
        x = round_bf16(np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False)).astype(np.float64)
        assert x.shape == (m, k) and array_identity(x) == spec["baseline_source_identity"]
        words = (x.astype("<f4").view("<u4") >> 16).astype("<u2").tolist()
        terms = [[bf16_term(int(w)) for w in row] for row in words]
        payload = cz.read(old["statistics"])
        assert sha256(payload).hexdigest() == old["statistics_sha256"]
        with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
            exponents = arrays["source_exponents"].tolist()
        unit = min([e for row in terms for c, e in row if c] +
                   [int(e) for grid in exponents for row in grid for e in row])
        scale_squared = F(2) ** (2 * unit)
        source = [[c << (e - unit) if c else 0 for c, e in row] for row in terms]
        gamma = min(F(scalar["trace"]), F(scalar["gamma_conditional_upper"]))
        case = dict(index=old["index"], family=old["family"], shape=[m, k, n],
                    selected_rows=spec["selected_rows"], fixed_weight_identity=old["fixed_weight_identity"],
                    source_identity=spec["baseline_source_identity"], unit_exponent=unit,
                    gamma_conditional_upper=str(gamma), readouts=[])
        for bi, bits in enumerate(BITS):
            qmax = 2 ** (bits - 1) - 1
            q = []
            for i, row in enumerate(source):
                encoded = []
                for start in range(0, k, 256):
                    step = 1 << (int(exponents[bi][i][start // 256]) - unit)
                    maximum = max(map(abs, row[start:start + 256]))
                    assert (maximum == 0 and exponents[bi][i][start // 256] == 0) or qmax * step < 2 * maximum <= 2 * qmax * step
                    encoded.extend(nearest_code(v, step, qmax) * step for v in row[start:start + 256])
                q.append(encoded)
            error = [[v - x for v, x in zip(row, original, strict=True)]
                     for row, original in zip(q, source, strict=True)]
            # Exact SOURCE Gram diagnostics only: never the receiving matrix W.
            qo, eo = np.asarray(q, dtype=object), np.asarray(error, dtype=object)
            qq, eq = qo @ qo.T, eo @ qo.T
            sq, se = list(map(sum, q)), list(map(sum, error))
            rows = []
            gates = [dict(budget=str(eps), raw=0, current=0, affine=0,
                          scenarios=[dict(lag=lag, latest=0, best=0) for lag in LAGS]) for eps in BUDGETS]
            improved = {str(lag): dict(latest=0, best=0) for lag in LAGS}
            for i in range(m):
                ee = sum(v * v for v in error[i])
                assert str(F(ee) * scale_squared) == scalar["readouts"][bi]["rows"][i]["residual_norm_squared"]
                base = fit_baseline(k, ee, int(qq[i, i]), int(eq[i, i]), se[i], sq[i])
                candidates = []
                for j in range(i):
                    energy, coefficient, norm = fit_extra(base, k, int(qq[j, j]), int(qq[i, j]),
                                                          int(eq[i, j]), sq[j], se[i], sq[i])
                    candidates.append(dict(key=j, residual_squared=str(energy * scale_squared),
                                           coefficient=str(coefficient), key_remainder_squared=str(norm * scale_squared)))
                energies = [F(record["residual_squared"]) for record in candidates]
                physical = {name: base[name] * scale_squared for name in ("raw", "current", "affine")}
                scenarios = []
                for lag in LAGS:
                    selection = select_key(energies, i, lag, physical["affine"])
                    for kind in ("latest", "best"):
                        improved[str(lag)][kind] += selection[kind] < physical["affine"]
                    scenarios.append(dict(lag=lag, **{key: str(v) if isinstance(v, F) else v for key, v in selection.items()}))
                reference = F(scalar["readouts"][bi]["rows"][i]["reference_squared_numerical"])
                for eps, gate in zip(BUDGETS, gates, strict=True):
                    threshold = eps * eps * reference
                    for name, value in physical.items():
                        gate[name] += gamma * value <= threshold
                    for selected, out in zip(scenarios, gate["scenarios"], strict=True):
                        for kind in ("latest", "best"):
                            out[kind] += gamma * F(selected[kind]) <= threshold
                rows.append(dict(row=i, **{name + "_squared": str(value) for name, value in physical.items()},
                                 candidates=candidates, scenarios=scenarios,
                                 reference_squared_numerical=str(reference)))
                candidates_count += i
            case["readouts"].append(dict(bits=bits, improved=improved, gates=gates, rows=rows))
            count += m
        report["cases"].append(case)
        save_report(args.output / "report.json", report)
        print(json.dumps({"case": case["index"], "family": case["family"],
                          "readouts": [{key: value for key, value in r.items() if key != "rows"} for r in case["readouts"]]}), flush=True)
    assert count == 1056
    report.update(status="complete", case_count=8, source_rows=352,
                  row_bit_cases=count, extra_key_candidates=candidates_count)
    save_report(args.output / "report.json", report)
    for archive in (iz, cz, fz):
        archive.close()


if __name__ == "__main__":
    main()
