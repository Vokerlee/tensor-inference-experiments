"""Finite source-only dual observation; exact receiving product/epilogue phase.

No reference output enters the observer. References only validate its interval
and measure ideal corrected outputs after the FP32 coefficient is chosen.
"""

import argparse
from collections import Counter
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
from compact_dual_observer import FORMATS, compile_format, observe
from experiment_evidence import save_report, source_provenance
from full_operator_geometry import reconstruct_w8
from native_scalar_gate import constant, normal, rational
from useful_product_geometry import nearest_code
from useful_product_output import aggregate_record, output_sse


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "2026-12-11-full-output-inputs": "a299aaf859d1815cb171db6e3f75cf2ef9929805d1cd0ed5e66b55644fddd3a5",
    "2026-12-12-coupled-ingress-opportunity": "6988af6524c80457c99f8dc2c5d55338ac7ffd95fb8ed82e608fffcaedaaf5c0",
    "2026-12-12-useful-product-output": "e41c175d4bda4a23ec3c2faca1ef4fa398048c41c844cdb5f5c26b5a50e750b8",
    "2026-12-12-prepared-output-projection": "90d747cad73d0e09d9230a139db0d5ba3f2023883c98b6af138efe66a87a33cf",
    "2026-12-12-native-generic-gate": "065f0cf9aa94b87f6ebf655c9f8353b9e11c236c55b901aaf5e4921ead530c07",
}


def capsule(name):
    folder = ROOT / "reports/statistics" / name
    manifest = json.loads((folder / "manifest.json").read_text())
    payload = (folder / "evidence.zip").read_bytes()
    assert sha256(payload).hexdigest() == manifest["capsule_sha256"] == PARENTS[name]
    archive = zipfile.ZipFile(io.BytesIO(payload))
    assert set(archive.namelist()) == set(manifest["members"])
    assert all(sha256(archive.read(k)).hexdigest() == h for k, h in manifest["members"].items())
    return manifest, archive


def document(archive):
    return json.loads(gzip.decompress(archive.read("report.json.gz")) if "report.json.gz" in archive.namelist() else archive.read("report.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", scope=__doc__,
                  **source_provenance(ROOT, (Path(__file__).name, "compact_dual_observer.py", "native_scalar_gate.py",
                                            "bounded_remote_parameters.py", "full_operator_geometry.py", "array_evidence_audit.py",
                                            "useful_product_geometry.py", "useful_product_output.py", "experiment_evidence.py")),
                  parents=PARENTS, formats=list(FORMATS), cases=[], metadata=[],
                  observer_has_no_reference_output=True, scalar_observation_and_coefficient_are_fp32=True,
                  receiving_product_and_output_epilogue_are_ideal=True,
                  native_backend_final_network_and_energy_validated=False)
    save_report(args.output / "report.json", report)
    opened = {name: capsule(name) for name in PARENTS}
    inputs, iz = opened["2026-12-11-full-output-inputs"]
    cz, oz, pz, nz = [opened[name][1] for name in list(PARENTS)[1:]]
    coupled, outputs, projection, native = map(document, (cz, oz, pz, nz))
    assert all(x["status"] == "complete" for x in (coupled, outputs, projection, native))
    parameters = download_cases(inputs["weight_selection"], args.transient_cache)
    assert parameters == native["parameters"]
    report["parameters"] = parameters
    prepared, families = {}, {}
    row_count = 0
    for spec, old, output, oracle in zip(inputs["cases"], coupled["cases"], outputs["cases"], projection["cases"], strict=True):
        assert spec["index"] == old["index"] == output["index"] == oracle["index"]
        m, k, n = old["shape"]
        x = round_bf16(np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False)).astype(float)
        assert array_identity(x) == spec["baseline_source_identity"]
        with np.load(io.BytesIO(oz.read(output["statistics"])), allow_pickle=False) as arrays:
            reference, products, b_int = [arrays[name].copy() for name in ("reference", "products", "constant")]
        with np.load(io.BytesIO(cz.read(old["statistics"])), allow_pickle=False) as arrays:
            grids = arrays["source_exponents"].tolist()
        unit, weight_unit = output["source_unit"], output["weight_unit"]
        wi = spec["weight_index"]
        if wi not in prepared:
            ws = inputs["weight_selection"]["cases"][wi]
            original = cached_tensor(args.transient_cache, ws, parameters["cases"][wi], "weight")
            w, exponents = reconstruct_w8(original.reshape(n, k))
            assert min(exponents) == weight_unit
            integer_w = np.ldexp(w, -weight_unit).astype(np.int64)
            b = np.ldexp(b_int.astype(float), weight_unit).astype(np.float32)
            normal(b)
            np.testing.assert_array_equal(b.astype(float), np.ldexp(b_int.astype(float), weight_unit))
            bound = n * int(np.abs(integer_w).max()) * int(np.abs(b_int).max())
            assert bound < 1 << 53
            g_int = integer_w.T @ b_int
            g = np.ldexp(g_int.astype(float), 2 * weight_unit)
            t = F(sum(int(v) ** 2 for v in b_int)) * F(2) ** (2 * weight_unit)
            assert t > 0
            upper = constant(t, True)
            storage = dict(b=b, g_exact_int=g_int)
            variants, format_records = {}, {}
            for kind in FORMATS:
                codes, decoded, steps, rho_exponents, rho = compile_format(g, kind)
                decoded_int = np.ldexp(decoded.astype(float), -2 * weight_unit).astype(np.int64)
                np.testing.assert_array_equal(decoded_int.astype(float), np.ldexp(decoded.astype(float), -2 * weight_unit))
                storage.update({kind + "_codes": codes, kind + "_steps": steps, kind + "_rho_exponents": rho_exponents})
                variants[kind] = decoded, rho
                format_records[kind] = dict(proposed_numeric_metadata_bytes=codes.nbytes + steps.nbytes + rho_exponents.nbytes + b.nbytes + 8,
                                            dual_codes_bytes=codes.nbytes, scale_bytes=steps.nbytes, error_header_bytes=rho_exponents.nbytes)
            filename = f"metadata{wi:02d}.npz"
            np.savez_compressed(args.output / filename, **storage)
            report["metadata"].append(dict(weight_index=wi, shape=[n, k], weight_unit=weight_unit,
                                           fixed_weight_identity=array_identity(w), norm_squared=str(t), norm_upper=float(upper),
                                           preparation_int64_absolute_bound=bound, formats=format_records,
                                           statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest()))
            prepared[wi] = w, g_int, t, upper, variants
        w, g_int, t, upper, variants = prepared[wi]
        assert array_identity(w) == old["fixed_weight_identity"] == output["fixed_weight_identity"]
        assert unit + 2 * weight_unit >= -126
        case = dict(index=spec["index"], family=spec["family"], shape=[m, k, n], weight_index=wi,
                    source_identity=spec["baseline_source_identity"], source_unit=unit, readouts=[])
        source_int = np.ldexp(x, -unit).astype(np.int64).tolist()
        for bi, bits in enumerate((4, 6, 8)):
            q_int = []
            for i, row in enumerate(source_int):
                reconstructed = []
                for start in range(0, k, 256):
                    step = 1 << (int(grids[bi][i][start // 256]) - unit)
                    reconstructed.extend(nearest_code(v, step, 2 ** (bits - 1) - 1) * step for v in row[start:start + 256])
                q_int.append(reconstructed)
            e_int = [[a - b for a, b in zip(q, original, strict=True)] for q, original in zip(q_int, source_int, strict=True)]
            e = np.ldexp(np.asarray(e_int, dtype=float), unit).astype(np.float32)
            np.testing.assert_array_equal(e.astype(float), np.ldexp(np.asarray(e_int, dtype=float), unit))
            np.testing.assert_array_equal(round_bf16(e), e)
            readout = dict(bits=bits, modes=[])
            for kind, (decoded, rho) in variants.items():
                rows, totals, counters, work = [], {name: F() for name in ("raw", "oracle", "corrected")}, dict(active=0, improved=0, harmed=0, tied=0), Counter()
                for i in range(m):
                    assert F(sum(abs(int(a) * int(b)) for a, b in zip(e_int[i], g_int, strict=True))) * F(2) ** (unit + 2 * weight_unit) < F(2) ** 125
                    observed = observe(e[i], decoded, rho, upper)
                    # Reference information appears ONLY after observe returned c.
                    truth = F(sum(int(a) * int(b) for a, b in zip(e_int[i], g_int, strict=True))) * F(2) ** (unit + 2 * weight_unit)
                    estimate, radius, c = [F(observed[name]) for name in ("estimate", "radius", "coefficient")]
                    assert estimate - radius <= truth <= estimate + radius
                    assert c * c * t <= 2 * min(c * (estimate - radius), c * (estimate + radius))
                    coefficient = c * F(2) ** (-unit)
                    energy = output_sse(reference[i], products[bi, i], b_int, [0] * n, (0, coefficient, 0)) * F(2) ** (2 * (unit + weight_unit))
                    raw = F(output["readouts"][bi]["rows"][i]["sse"]["raw"])
                    ideal = F(oracle["readouts"][bi]["rows"][i]["sse"]["projected"])
                    assert ideal <= energy <= raw
                    values = dict(raw=raw, oracle=ideal, corrected=energy)
                    for name, value in values.items():
                        totals[name] += value
                    counters["active"] += c != 0
                    counters["improved" if energy < raw else "harmed" if energy > raw else "tied"] += 1
                    work.update(observed["work"])
                    rows.append(dict(row=i, **observed, exact_cross=str(truth), sse={name: str(v) for name, v in values.items()}))
                    row_count += 1
                readout["modes"].append(dict(format=kind, **counters, work=dict(work), totals={name: aggregate_record(v) for name, v in totals.items()}, rows=rows))
                family = families.setdefault(spec["family"], {}).setdefault(str(bits), {}).setdefault(kind, {name: F() for name in totals})
                for name, value in totals.items():
                    family[name] += value
            case["readouts"].append(readout)
        report["cases"].append(case)
        save_report(args.output / "report.json", report)
    assert row_count == 3168
    report.update(status="complete", row_bit_format_cases=row_count,
                  families={f: {b: {kind: {name: aggregate_record(v) for name, v in totals.items()} for kind, totals in modes.items()} for b, modes in entries.items()} for f, entries in families.items()},
                  descriptive_sse_over_raw={f: {b: {kind: {name: float(v / totals["raw"]) if totals["raw"] else None for name, v in totals.items()} for kind, totals in modes.items()} for b, modes in entries.items()} for f, entries in families.items()})
    save_report(args.output / "report.json", report)
    print(json.dumps(dict(descriptive_sse_over_raw=report["descriptive_sse_over_raw"])), flush=True)
    for _, archive in opened.values():
        archive.close()


if __name__ == "__main__":
    main()
