"""Exact complete-output counterfactuals for fixed source-only cache policies.

Receiving products are OFFLINE diagnostics, never extra runtime observers.
Exact cache values/rational epilogues are ideal, not native FP32 execution.
"""

import argparse
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bounded_remote_parameters import cached_tensor, download_cases
from experiment_evidence import save_report, source_provenance
from full_operator_geometry import reconstruct_w8
from useful_product_geometry import nearest_code
from useful_product_output import aggregate_record, coefficients, dot_range, output_sse


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "2026-12-11-full-output-inputs": "a299aaf859d1815cb171db6e3f75cf2ef9929805d1cd0ed5e66b55644fddd3a5",
    "2026-12-12-coupled-ingress-opportunity": "6988af6524c80457c99f8dc2c5d55338ac7ffd95fb8ed82e608fffcaedaaf5c0",
    "2026-12-12-useful-product-geometry": "cf818c2b8f4b7c2cb59ef1054b600eee674b16e6c28d7eb23da82a3e6ef3f330",
    "2026-12-12-native-generic-gate": "065f0cf9aa94b87f6ebf655c9f8353b9e11c236c55b901aaf5e4921ead530c07",
}
POLICIES = ("raw", "current", "affine", "latest1", "best1", "latest8", "best8", "latest128", "best128")
BUDGETS = (F(1, 200), F(1, 100), F(1, 50), F(1, 20))


def capsule(name):
    folder = ROOT / "reports/statistics" / name
    manifest = json.loads((folder / "manifest.json").read_text())
    payload = (folder / "evidence.zip").read_bytes()
    assert sha256(payload).hexdigest() == manifest["capsule_sha256"] == PARENTS[name]
    archive = zipfile.ZipFile(io.BytesIO(payload))
    assert set(archive.namelist()) == set(manifest["members"])
    assert all(sha256(archive.read(k)).hexdigest() == v for k, v in manifest["members"].items())
    return manifest, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", scope=__doc__,
                  **source_provenance(ROOT, (Path(__file__).name, "useful_product_output.py",
                                            "useful_product_geometry.py", "bounded_remote_parameters.py",
                                            "full_operator_geometry.py", "array_evidence_audit.py", "experiment_evidence.py")),
                  parents=PARENTS, bits=[4, 6, 8], policies=list(POLICIES), budgets=list(map(str, BUDGETS)),
                  exact_cache_and_rational_epilogue_are_ideal=True,
                  receiving_products_are_offline_only=True,
                  native_policy_or_final_network_or_energy_validated=False, cases=[])
    save_report(args.output / "report.json", report)
    opened = {name: capsule(name) for name in PARENTS}
    inputs, iz = opened["2026-12-11-full-output-inputs"]
    cz, gz, nz = [opened[name][1] for name in list(PARENTS)[1:]]
    coupled = json.loads(cz.read("report.json"))
    geometry = json.loads(gzip.decompress(gz.read("report.json.gz")))
    native = json.loads(nz.read("report.json"))
    assert coupled["status"] == geometry["status"] == native["status"] == "complete"
    assert len(inputs["cases"]) == len(coupled["cases"]) == len(geometry["cases"]) == 8
    parameters = download_cases(inputs["weight_selection"], args.transient_cache)
    assert parameters == native["parameters"]
    report["parameters"] = parameters
    prepared, families = {}, {}
    count = 0
    for spec, old, source_case in zip(inputs["cases"], coupled["cases"], geometry["cases"], strict=True):
        assert spec["index"] == old["index"] == source_case["index"]
        m, k, n = old["shape"]
        x = round_bf16(np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False)).astype(np.float64)
        assert array_identity(x) == spec["baseline_source_identity"]
        unit = source_case["unit_exponent"]
        scaled = np.ldexp(x, -unit)
        assert np.isfinite(scaled).all() and np.abs(scaled).max() < 2 ** 62
        xi = scaled.astype(np.int64)
        np.testing.assert_array_equal(xi.astype(float), scaled)
        wi = spec["weight_index"]
        if wi not in prepared:
            ws = inputs["weight_selection"]["cases"][wi]
            raw = cached_tensor(args.transient_cache, ws, parameters["cases"][wi], "weight")
            w, exponents = reconstruct_w8(raw.reshape(n, k))
            weight_unit = min(exponents)
            integer_w = np.ldexp(w, -weight_unit).astype(np.int64)
            np.testing.assert_array_equal(np.ldexp(integer_w.astype(float), weight_unit), w)
            prepared[wi] = w, integer_w, weight_unit
        w, integer_w, weight_unit = prepared[wi]
        assert array_identity(w) == source_case["fixed_weight_identity"] == old["fixed_weight_identity"]
        raw_pair = cz.read(old["statistics"])
        assert sha256(raw_pair).hexdigest() == old["statistics_sha256"]
        with np.load(io.BytesIO(raw_pair), allow_pickle=False) as arrays:
            grids = arrays["source_exponents"].tolist()
        sources = xi.tolist()
        quantized = []
        for bi, bits in enumerate(report["bits"]):
            rows = []
            for i, original in enumerate(sources):
                row = []
                for start in range(0, k, 256):
                    step = 1 << (int(grids[bi][i][start // 256]) - unit)
                    row.extend(nearest_code(v, step, 2 ** (bits - 1) - 1) * step for v in original[start:start + 256])
                rows.append(row)
            quantized.append(np.asarray(rows, dtype=np.int64))
        peak = max(int(np.abs(xi).max()), *(int(np.abs(q).max()) for q in quantized), 1)
        safety = dot_range(k, peak, int(np.abs(integer_w).max()))
        reference = xi @ integer_w.T
        products = np.stack([q @ integer_w.T for q in quantized])
        constant = integer_w.sum(axis=1)
        filename = f"case{spec['index']:02d}.npz"
        np.savez_compressed(args.output / filename, reference=reference, products=products, constant=constant)
        physical_unit = F(2) ** (2 * (unit + weight_unit))
        case = dict(index=spec["index"], family=spec["family"], shape=[m, k, n], selected_rows=spec["selected_rows"],
                    source_identity=spec["baseline_source_identity"], fixed_weight_identity=old["fixed_weight_identity"],
                    source_unit=unit, weight_unit=weight_unit, int64_absolute_dot_bound=safety,
                    statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest(), readouts=[])
        for bi, bits in enumerate(report["bits"]):
            q = quantized[bi].tolist()
            totals = {name: F() for name in POLICIES}
            comparison = {name: dict(improved=0, harmed=0, tied=0) for name in POLICIES}
            gates = [dict(budget=str(eps), counts={name: 0 for name in POLICIES}) for eps in BUDGETS]
            rows = []
            for i, parent_row in enumerate(source_case["readouts"][bi]["rows"]):
                affine = coefficients(sources[i], q[i])
                e = [a - b for a, b in zip(q[i], sources[i], strict=True)]
                eq, qq = sum(a * b for a, b in zip(e, q[i], strict=True)), sum(v * v for v in q[i])
                fits = dict(raw=(F(), F(), F()), current=(F(eq, qq) if qq else F(), F(), F()), affine=affine)
                keys = {name: None for name in POLICIES}
                for scenario in parent_row["scenarios"]:
                    for kind in ("latest", "best"):
                        name, key = kind + str(scenario["lag"]), scenario[kind + "_key"]
                        keys[name] = key
                        fits[name] = affine if key is None else coefficients(sources[i], q[i], q[key])
                        if key is not None:
                            assert str(fits[name][2]) == parent_row["candidates"][key]["coefficient"]
                values = {}
                for name in POLICIES:
                    key = keys[name]
                    previous = [0] * n if key is None else products[bi, key]
                    values[name] = output_sse(reference[i], products[bi, i], constant, previous, fits[name]) * physical_unit
                reference_squared = sum(int(v) ** 2 for v in reference[i]) * physical_unit
                for name, value in values.items():
                    totals[name] += value
                    comparison[name]["improved" if value < values["affine"] else "harmed" if value > values["affine"] else "tied"] += 1
                for eps, gate in zip(BUDGETS, gates, strict=True):
                    for name, value in values.items():
                        gate["counts"][name] += value <= eps * eps * reference_squared
                rows.append(dict(row=i, reference_squared=str(reference_squared), sse={name: str(v) for name, v in values.items()},
                                 fits={name: list(map(str, fit)) for name, fit in fits.items()}, keys=keys))
            readout = dict(bits=bits, totals={name: str(v) for name, v in totals.items()}, comparison=comparison, gates=gates, rows=rows)
            case["readouts"].append(readout)
            family = families.setdefault(spec["family"], {}).setdefault(str(bits), {name: F() for name in POLICIES})
            for name in POLICIES:
                family[name] += totals[name]
            count += m
        report["cases"].append(case)
        save_report(args.output / "report.json", report)
        print(json.dumps({"case": case["index"], "readouts": [{key: value for key, value in r.items() if key != "rows"} for r in case["readouts"]]}), flush=True)
    assert count == 1056
    report.update(status="complete", row_bit_cases=count,
                  aggregate_encoding="signed numerator hex / positive denominator hex",
                  families={family: {bits: {name: aggregate_record(value) for name, value in totals.items()} for bits, totals in entries.items()}
                            for family, entries in families.items()},
                  descriptive_sse_over_affine={family: {bits: {name: float(value / totals["affine"]) if totals["affine"] else None
                                                               for name, value in totals.items()} for bits, totals in entries.items()}
                                               for family, entries in families.items()})
    save_report(args.output / "report.json", report)
    print(json.dumps(dict(descriptive_sse_over_affine=report["descriptive_sse_over_affine"])), flush=True)
    for _, archive in opened.values():
        archive.close()


if __name__ == "__main__":
    main()
