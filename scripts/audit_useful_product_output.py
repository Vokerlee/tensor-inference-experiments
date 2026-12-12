"""Independent exact product replay, generic fits and output-Gram errors."""

import argparse
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from array_evidence_audit import array_identity
from audit_useful_product_geometry import source_terms
from bounded_remote_parameters import cached_tensor
from full_operator_geometry import reconstruct_w8


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "2026-12-11-full-output-inputs": "a299aaf859d1815cb171db6e3f75cf2ef9929805d1cd0ed5e66b55644fddd3a5",
    "2026-12-12-coupled-ingress-opportunity": "6988af6524c80457c99f8dc2c5d55338ac7ffd95fb8ed82e608fffcaedaaf5c0",
    "2026-12-12-useful-product-geometry": "cf818c2b8f4b7c2cb59ef1054b600eee674b16e6c28d7eb23da82a3e6ef3f330",
    "2026-12-12-native-generic-gate": "065f0cf9aa94b87f6ebf655c9f8353b9e11c236c55b901aaf5e4921ead530c07",
}
POLICIES = ["raw", "current", "affine", "latest1", "best1", "latest8", "best8", "latest128", "best128"]


def capsule(name):
    folder = ROOT / "reports/statistics" / name
    manifest = json.loads((folder / "manifest.json").read_text())
    payload = (folder / "evidence.zip").read_bytes()
    assert sha256(payload).hexdigest() == manifest["capsule_sha256"] == PARENTS[name]
    z = zipfile.ZipFile(io.BytesIO(payload))
    assert set(z.namelist()) == set(manifest["members"])
    assert all(sha256(z.read(k)).hexdigest() == v for k, v in manifest["members"].items())
    return manifest, z


def dot(left, right):
    return sum(int(a) * int(b) for a, b in zip(left, right, strict=True))


def solve_gram(gram, inner):
    matrix, rhs = [list(map(F, row)) for row in gram], list(map(F, inner))
    active = []
    for i in range(len(rhs)):
        pivot = matrix[i][i]
        assert pivot >= 0
        if not pivot:
            assert rhs[i] == 0 and all(matrix[i][j] == 0 for j in range(i, len(rhs)))
            continue
        active.append(i)
        for j in range(i + 1, len(rhs)):
            ratio = matrix[j][i] / pivot
            rhs[j] -= ratio * rhs[i]
            for h in range(i + 1, len(rhs)):
                matrix[j][h] -= ratio * matrix[i][h]
    answer = [F() for _ in rhs]
    for i in reversed(active):
        answer[i] = (rhs[i] - sum(matrix[i][j] * answer[j] for j in range(i + 1, len(rhs)))) / matrix[i][i]
    return answer


def gram_sse(reference, current, constant, previous, fit):
    basis = [[int(a) - int(b) for a, b in zip(current, reference, strict=True)],
             list(current), list(constant), list(previous)]
    factors = [F(1)] + [-F(value) for value in fit]
    value = sum(factors[i] * factors[j] * dot(basis[i], basis[j]) for i in range(4) for j in range(4))
    assert value >= 0
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    raw_report = (args.directory / "report.json").read_bytes()
    report = json.loads(raw_report)
    assert report["status"] == "complete" and report["parents"] == PARENTS
    assert report["bits"] == [4, 6, 8] and report["policies"] == POLICIES
    assert report["budgets"] == ["1/200", "1/100", "1/50", "1/20"]
    assert report["exact_cache_and_rational_epilogue_are_ideal"] is True
    assert report["receiving_products_are_offline_only"] is True
    assert report["native_policy_or_final_network_or_energy_validated"] is False
    for name, digest in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    opened = {name: capsule(name) for name in PARENTS}
    inputs, iz = opened["2026-12-11-full-output-inputs"]
    cz, gz, nz = [opened[name][1] for name in list(PARENTS)[1:]]
    coupled, geometry, native = json.loads(cz.read("report.json")), json.loads(gzip.decompress(gz.read("report.json.gz"))), json.loads(nz.read("report.json"))
    assert report["parameters"] == native["parameters"]
    assert len(report["cases"]) == len(inputs["cases"]) == len(coupled["cases"]) == len(geometry["cases"]) == 8
    count = errors = scalars = 0
    families = {}
    for case, spec, old, source_case in zip(report["cases"], inputs["cases"], coupled["cases"], geometry["cases"], strict=True):
        assert case["index"] == spec["index"] == old["index"] == source_case["index"]
        assert case["shape"] == old["shape"] == source_case["shape"]
        assert case["family"] == spec["family"] and case["selected_rows"] == spec["selected_rows"]
        m, k, n = case["shape"]
        source = np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False)
        assert source.shape == (m, k) and source.dtype == np.dtype("<f4")
        terms, identity = source_terms(source.tobytes(), (m, k))
        assert case["source_identity"] == spec["baseline_source_identity"] == identity
        unit = source_case["unit_exponent"]
        assert case["source_unit"] == unit
        flat = [value * 2 ** (exponent - unit) if value else 0 for value, exponent in terms]
        xi = np.asarray(flat, dtype=np.int64).reshape(m, k)
        wi = spec["weight_index"]
        ws = inputs["weight_selection"]["cases"][wi]
        original = cached_tensor(args.transient_cache, ws, report["parameters"]["cases"][wi], "weight")
        w, exponents = reconstruct_w8(original.reshape(n, k))
        weight_unit = min(exponents)
        integer_w = np.ldexp(w, -weight_unit).astype(np.int64)
        assert case["weight_unit"] == weight_unit
        assert array_identity(w) == case["fixed_weight_identity"] == old["fixed_weight_identity"] == source_case["fixed_weight_identity"]
        np.testing.assert_array_equal(np.ldexp(integer_w.astype(float), weight_unit), w)
        with np.load(io.BytesIO(cz.read(old["statistics"])), allow_pickle=False) as arrays:
            grids = arrays["source_exponents"].tolist()
        quantized = []
        sources = xi.tolist()
        for bi, bits in enumerate(report["bits"]):
            rows = []
            for i, original_row in enumerate(sources):
                row = []
                for start in range(0, k, 256):
                    step = 2 ** (int(grids[bi][i][start // 256]) - unit)
                    for value in original_row[start:start + 256]:
                        code = round(F(value, step))
                        assert abs(code) <= 2 ** (bits - 1) - 1
                        row.append(code * step)
                rows.append(row)
            quantized.append(np.asarray(rows, dtype=np.int64))
        peak = max(int(np.abs(xi).max()), *(int(np.abs(q).max()) for q in quantized), 1)
        bound = k * peak * int(np.abs(integer_w).max())
        assert bound < 1 << 62 and case["int64_absolute_dot_bound"] == bound
        payload = (args.directory / case["statistics"]).read_bytes()
        assert sha256(payload).hexdigest() == case["statistics_sha256"]
        with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
            assert set(arrays.files) == {"reference", "products", "constant"}
            reference, products, constant = [arrays[name].copy() for name in ("reference", "products", "constant")]
        assert reference.dtype == products.dtype == constant.dtype == np.dtype("int64")
        np.testing.assert_array_equal(reference, np.einsum("ik,jk->ij", xi, integer_w, optimize=False))
        for q, actual in zip(quantized, products, strict=True):
            np.testing.assert_array_equal(actual, np.einsum("ik,jk->ij", q, integer_w, optimize=False))
        np.testing.assert_array_equal(constant, np.einsum("jk->j", integer_w, optimize=False))
        scalars += reference.size + products.size + constant.size
        physical_unit = F(2) ** (2 * (unit + weight_unit))
        for bi, readout in enumerate(case["readouts"]):
            assert readout["bits"] == report["bits"][bi]
            q = quantized[bi].tolist()
            totals = {name: F() for name in POLICIES}
            comparison = {name: dict(improved=0, harmed=0, tied=0) for name in POLICIES}
            gates = [dict(budget=b, counts={name: 0 for name in POLICIES}) for b in report["budgets"]]
            assert len(readout["rows"]) == m
            for i, saved in enumerate(readout["rows"]):
                assert saved["row"] == i
                parent = source_case["readouts"][bi]["rows"][i]
                e = [a - b for a, b in zip(q[i], sources[i], strict=True)]
                ones, zero = [1] * k, [0] * k
                def fit(extra):
                    basis = [ones, q[i], extra]
                    b, a, c = solve_gram([[dot(u, v) for v in basis] for u in basis], [dot(u, e) for u in basis])
                    return a, b, c
                affine = fit(zero)
                qq = dot(q[i], q[i])
                fits = dict(raw=(F(), F(), F()), current=(F(dot(e, q[i]), qq) if qq else F(), F(), F()), affine=affine)
                keys = {name: None for name in POLICIES}
                for scenario in parent["scenarios"]:
                    for kind in ("latest", "best"):
                        name, key = kind + str(scenario["lag"]), scenario[kind + "_key"]
                        assert key is None or key <= i - scenario["lag"]
                        keys[name] = key
                        fits[name] = affine if key is None else fit(q[key])
                        if key is not None:
                            assert str(fits[name][2]) == parent["candidates"][key]["coefficient"]
                assert saved["keys"] == keys and saved["fits"] == {name: list(map(str, v)) for name, v in fits.items()}
                reference_squared = dot(reference[i], reference[i]) * physical_unit
                assert saved["reference_squared"] == str(reference_squared)
                values = {}
                for name in POLICIES:
                    previous = [0] * n if keys[name] is None else products[bi, keys[name]]
                    values[name] = gram_sse(reference[i], products[bi, i], constant, previous, fits[name]) * physical_unit
                    assert saved["sse"][name] == str(values[name])
                    totals[name] += values[name]
                    comparison[name]["improved" if values[name] < F(saved["sse"]["affine"]) else "harmed" if values[name] > F(saved["sse"]["affine"]) else "tied"] += 1
                    errors += 1
                for gate in gates:
                    threshold = F(gate["budget"]) ** 2 * reference_squared
                    for name, value in values.items():
                        gate["counts"][name] += value <= threshold
                count += 1
            assert readout["totals"] == {name: str(v) for name, v in totals.items()}
            assert readout["comparison"] == comparison and readout["gates"] == gates
            family = families.setdefault(spec["family"], {}).setdefault(str(readout["bits"]), {name: F() for name in POLICIES})
            for name in POLICIES:
                family[name] += totals[name]
    assert count == report["row_bit_cases"] == 1056
    assert report["aggregate_encoding"] == "signed numerator hex / positive denominator hex"
    assert report["families"] == {f: {b: {name: dict(numerator_hex=hex(v.numerator), denominator_hex=hex(v.denominator))
                                         for name, v in sums.items()} for b, sums in entries.items()} for f, entries in families.items()}
    assert report["descriptive_sse_over_affine"] == {f: {b: {name: float(v / sums["affine"]) if sums["affine"] else None
                                                            for name, v in sums.items()} for b, sums in entries.items()} for f, entries in families.items()}
    audit = dict(status="passed", row_bit_cases=count, exact_output_sse_checks=errors,
                 exact_product_scalars=scalars, report_sha256=sha256(raw_report).hexdigest(),
                 auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)
    for _, archive in opened.values():
        archive.close()


if __name__ == "__main__":
    main()
