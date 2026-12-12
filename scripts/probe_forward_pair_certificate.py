"""Optimistic full-forward pair/Cauchy certificate screen on existing evidence.

No new weights, neural calls, receiving products, Grams, eigensolves or draws.
True-output denominators are unpaid offline controls, not runtime observations.
"""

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
from forward_pair_certificate import (
    bf16_value, dyadic, formation_bound, pair_energies, radical_sum_squared_bounds, residual,
)


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "2026-12-11-full-output-inputs": "a299aaf859d1815cb171db6e3f75cf2ef9929805d1cd0ed5e66b55644fddd3a5",
    "2026-12-12-coupled-ingress-opportunity": "6988af6524c80457c99f8dc2c5d55338ac7ffd95fb8ed82e608fffcaedaaf5c0",
    "2026-12-11-full-output-opportunity": "1db07c365e8271a5b3dd93cb0b253b82e29b4a2dab35b1643775e6f04cf52182",
}
BITS = (4, 6, 8)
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


def tape_hash(values):
    return sha256("\n".join(map(str, values)).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", scope=__doc__,
                  **source_provenance(ROOT, (Path(__file__).name, "forward_pair_certificate.py",
                                            "array_evidence_audit.py", "experiment_evidence.py")),
                  parents=PARENTS, bits=list(BITS), budgets=list(map(str, BUDGETS)), cases=[],
                  class_scope="Fixed adjacent pairs; positive-weight triangle/Cauchy composition",
                  conditional_formation_model="Standard IEEE binary64 dot <=2K operations and positive row sum <=N; no range failures",
                  denominator_is_offline_true_output_norm=True,
                  native_policy_or_final_network_or_energy_validated=False)
    save_report(args.output / "report.json", report)
    inputs, iz = capsule("2026-12-11-full-output-inputs")
    _, cz = capsule("2026-12-12-coupled-ingress-opportunity")
    _, fz = capsule("2026-12-11-full-output-opportunity")
    coupled, full = [json.loads(z.read("report.json")) for z in (cz, fz)]
    assert coupled["status"] == full["status"] == "complete"
    assert len(inputs["cases"]) == len(coupled["cases"]) == len(full["cases"]) == 8
    total_rows = 0
    for spec, old, scalar in zip(inputs["cases"], coupled["cases"], full["cases"], strict=True):
        assert spec["index"] == old["index"] == scalar["index"]
        assert old["fixed_weight_identity"] == scalar["fixed_weight_identity"]
        raw = iz.read(spec["source"])
        assert sha256(raw).hexdigest() == inputs["members"][spec["source"]]
        x = round_bf16(np.load(io.BytesIO(raw), allow_pickle=False)).astype(np.float64)
        assert array_identity(x) == spec["baseline_source_identity"]
        words = (x.astype("<f4").view("<u4") >> 16).astype("<u2")
        assert [len(x), x.shape[1], scalar["selected_matrix_shape"][2]] == old["shape"] == scalar["selected_matrix_shape"]
        m, k, n = old["shape"]
        assert k % 2 == 0
        pair_bytes, full_bytes = cz.read(old["statistics"]), fz.read(scalar["statistics"])
        assert sha256(pair_bytes).hexdigest() == old["statistics_sha256"]
        assert sha256(full_bytes).hexdigest() == scalar["statistics_sha256"]
        with np.load(io.BytesIO(pair_bytes), allow_pickle=False) as arrays:
            grams = arrays["gram_codes"].astype(object).tolist()
            weight_exponents = list(map(int, arrays["pair_weight_exponents"]))
            source_exponents = arrays["source_exponents"].tolist()
            measured_errors = arrays["rne_squared"].tolist()
        with np.load(io.BytesIO(full_bytes), allow_pickle=False) as arrays:
            references = arrays["reference_squared"].tolist()
        grams = [list(map(int, row)) for row in grams]
        assert len(grams) == len(weight_exponents) == k // 2
        assert all(0 <= a <= n * 127 ** 2 and 0 <= b <= n * 127 ** 2 and c * c <= a * b for a, b, c in grams)
        trace = sum((dyadic(a + b, 2 * e) for (a, b, _), e in zip(grams, weight_exponents, strict=True)), F())
        gamma = formation_bound(F(scalar["gamma_gershgorin"]), trace, n, k, weight_exponents)
        spectral = F(scalar["gamma_spectral_numerical"])
        case = dict(index=old["index"], family=old["family"], shape=[m, k, n],
                    fixed_weight_identity=old["fixed_weight_identity"], source_identity=spec["baseline_source_identity"],
                    trace=str(trace), gamma_conditional_upper=str(gamma),
                    gamma_spectral_numerical=str(spectral), pairs_per_row=k // 2, readouts=[])
        for bit_index, bits in enumerate(BITS):
            counters = dict(excluded=0, possible=0, unresolved=0, below_spectral_numerical=0)
            gates = [dict(budget=str(eps), strong=0, combined=0, measured_rne=0) for eps in BUDGETS]
            rows = []
            for row in range(m):
                errors = []
                for first in range(0, k, 256):
                    exponent = int(source_exponents[bit_index][row][first // 256])
                    values = list(map(bf16_value, map(int, words[row, first:first + 256])))
                    maximum = max(map(abs, values))
                    step = dyadic(1, exponent)
                    qmax = 2 ** (bits - 1) - 1
                    assert (maximum == 0 and exponent == 0) or qmax * step / 2 < maximum <= qmax * step
                    errors.extend(residual(int(w), exponent, qmax) for w in words[row, first:first + 256])
                energies = pair_energies(errors, grams, weight_exponents)
                low, high, root_step = radical_sum_squared_bounds(energies)
                norm_squared = sum((e * e for e in errors), F())
                strong = min(trace, gamma) * norm_squared
                classification = "excluded" if low >= strong else "possible" if high < strong else "unresolved"
                counters[classification] += 1
                counters["below_spectral_numerical"] += high < spectral * norm_squared
                reference, measured = F(references[row]), F(measured_errors[bit_index][row])
                assert reference >= 0 and measured >= 0
                for eps, gate in zip(BUDGETS, gates, strict=True):
                    threshold = eps * eps * reference
                    gate["strong"] += strong <= threshold
                    gate["combined"] += min(strong, high) <= threshold
                    gate["measured_rne"] += measured <= threshold
                rows.append(dict(row=row, residual_norm_squared=str(norm_squared),
                                 residual_sha256=tape_hash(errors), pair_energy_sha256=tape_hash(energies),
                                 pair_bound_lower=str(low), pair_bound_upper=str(high), root_step=root_step,
                                 strong_bound=str(strong), classification=classification,
                                 reference_squared_numerical=str(reference), measured_rne_squared_numerical=str(measured)))
            case["readouts"].append(dict(bits=bits, **counters, gates=gates, rows=rows))
            total_rows += m
        report["cases"].append(case)
        save_report(args.output / "report.json", report)
        print(json.dumps({"case": case["index"], "family": case["family"],
                          "readouts": [{key: value for key, value in readout.items() if key != "rows"}
                                       for readout in case["readouts"]]}), flush=True)
    iz.close()
    cz.close()
    fz.close()
    assert total_rows == 1056
    report.update(status="complete", case_count=8, source_rows=352, row_bit_cases=1056)
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
