"""Finite A8 correction on saved emitted products; no new receiving GEMM."""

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
from experiment_evidence import save_report, source_provenance
from finite_dual_correction import correct, epilogue
from full_operator_geometry import reconstruct_w8
from native_scalar_gate import constant, gamma
from useful_product_output import aggregate_record


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "2026-12-11-full-output-inputs": "a299aaf859d1815cb171db6e3f75cf2ef9929805d1cd0ed5e66b55644fddd3a5",
    "2026-12-12-coupled-ingress-opportunity": "6988af6524c80457c99f8dc2c5d55338ac7ffd95fb8ed82e608fffcaedaaf5c0",
    "2026-12-12-useful-product-output": "e41c175d4bda4a23ec3c2faca1ef4fa398048c41c844cdb5f5c26b5a50e750b8",
    "2026-12-12-native-generic-gate": "065f0cf9aa94b87f6ebf655c9f8353b9e11c236c55b901aaf5e4921ead530c07",
    "2026-12-12-compact-dual-observer": "0194c9c4980b293827784b9b736b9289562156384510b50221c94c6d6aa0e9d7",
}


def load(name):
    folder = ROOT / "reports/statistics" / name
    manifest = json.loads((folder / "manifest.json").read_text())
    data = (folder / "evidence.zip").read_bytes()
    assert sha256(data).hexdigest() == manifest["capsule_sha256"] == PARENTS[name]
    z = zipfile.ZipFile(io.BytesIO(data))
    assert set(z.namelist()) == set(manifest["members"])
    assert all(sha256(z.read(n)).hexdigest() == h for n, h in manifest["members"].items())
    report = json.loads(gzip.decompress(z.read("report.json.gz")) if "report.json.gz" in z.namelist() else z.read("report.json")) if "report.json" in z.namelist() or "report.json.gz" in z.namelist() else manifest
    return manifest, z, report


def arrays(z, name):
    with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def exact_errors(values, reference, unit):
    """Offline exact integer-lattice errors; no rational scalar runtime unit."""
    pairs = [float(v).as_integer_ratio() for v in values]
    common = min(unit, *(1 - d.bit_length() for _, d in pairs))
    error = [(n << (1 - d.bit_length() - common)) - (int(y) << (unit - common))
             for (n, d), y in zip(pairs, reference, strict=True)]
    return error, common


def sse(values, reference, unit):
    errors, common = exact_errors(values, reference, unit)
    return F(sum(v * v for v in errors)) * F(2) ** (2 * common)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", scope=__doc__,
                  **source_provenance(ROOT, (Path(__file__).name, "finite_dual_correction.py", "compact_dual_observer.py",
                                            "native_scalar_gate.py", "bounded_remote_parameters.py", "full_operator_geometry.py",
                                            "array_evidence_audit.py", "useful_product_geometry.py", "useful_product_output.py", "experiment_evidence.py")),
                  parents=PARENTS, bits=8, formats=["fp32", "bf16", "int8"], cases=[], metadata=[],
                  runtime_reference_output=False, receiving_products_reused_not_recomputed=True,
                  epilogue="FP32 multiply then FP32 subtract; zero bypass",
                  custom_device_network_or_energy_validated=False)
    save_report(args.output / "report.json", report)
    opened = {name: load(name) for name in PARENTS}
    inputs, iz, _ = opened["2026-12-11-full-output-inputs"]
    _, cz, coupled = opened["2026-12-12-coupled-ingress-opportunity"]
    _, oz, output_report = opened["2026-12-12-useful-product-output"]
    _, nz, native = opened["2026-12-12-native-generic-gate"]
    _, dz, dual = opened["2026-12-12-compact-dual-observer"]
    report["parameters"] = download_cases(inputs["weight_selection"], args.transient_cache)
    assert report["parameters"] == native["parameters"] == dual["parameters"]
    prepared, families = {}, {}
    count = 0
    for spec, old, output, nc, dc in zip(inputs["cases"], coupled["cases"], output_report["cases"], native["cases"], dual["cases"], strict=True):
        assert spec["index"] == old["index"] == output["index"] == nc["index"] == dc["index"]
        m, k, n = old["shape"]
        wi, unit, wu = spec["weight_index"], output["source_unit"], output["weight_unit"]
        source = round_bf16(np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False))
        assert array_identity(source.astype(float)) == spec["baseline_source_identity"]
        q = source.copy()
        exponents = arrays(cz, old["statistics"])["source_exponents"][2]
        for row in range(m):
            for j, first in enumerate(range(0, k, 256)):
                step = int(exponents[row, j])
                codes = np.rint(np.ldexp(source[row, first:first + 256], -step)).astype(np.int32)
                assert np.abs(codes).max() <= 127
                # The saved integer backend reconstructs code zero as +0.
                q[row, first:first + 256] = np.ldexp(codes.astype(np.float32), step)
        assert array_identity(q) == nc["native_candidate_identity"]
        np.testing.assert_array_equal(round_bf16(q), q)
        error = np.float32(q - source)
        np.testing.assert_array_equal(error.astype(float), q.astype(float) - source.astype(float))
        reference_data = arrays(oz, output["statistics"])
        reference = reference_data["reference"]
        low = arrays(nz, nc["statistics"])["low_output"]
        assert low.shape == (m, n) and low.dtype == np.dtype("float32")
        desc = next(d for d in dual["metadata"] if d["weight_index"] == wi)
        saved = arrays(dz, desc["statistics"])
        b = saved["b"]
        if wi not in prepared:
            ws = inputs["weight_selection"]["cases"][wi]
            original = cached_tensor(args.transient_cache, ws, report["parameters"]["cases"][wi], "weight")
            w, _ = reconstruct_w8(original.reshape(n, k))
            assert array_identity(w) == desc["fixed_weight_identity"] == old["fixed_weight_identity"]
            weight_int = np.ldexp(w, -wu).astype(np.int64)
            b_int = reference_data["constant"]
            np.testing.assert_array_equal(b.astype(float), np.ldexp(b_int.astype(float), wu))
            assert n * int(np.abs(weight_int).max()) * max(1, int(np.abs(b_int).max())) < 1 << 53
            alpha, beta, exact = [], [], []
            for first in range(0, k, 256):
                tile = weight_int[:, first:first + 256]
                aa = F(int(np.max(np.sum(np.abs(tile * b_int[:, None]), axis=0)))) * F(2) ** (2 * wu)
                bb = F(int(np.max(np.sum(np.abs(tile), axis=0)))) * F(2) ** wu
                alpha.append(constant(aa, True)); beta.append(constant(bb, True)); exact.append([str(aa), str(bb)])
            metadata = dict(alpha=np.array(alpha), beta=np.array(beta), merge_gamma=constant(gamma(len(alpha)), True),
                            norm_upper=np.float32(desc["norm_upper"]),
                            b_l1_upper=constant(sum(abs(F(float(v))) for v in b), True),
                            b_inf_upper=np.max(np.abs(b)))
            filename = f"bounds{wi:02d}.npz"
            np.savez_compressed(args.output / filename, **metadata)
            rec = dict(weight_index=wi, shape=[n, k], group_exact_alpha_beta=exact,
                       added_numeric_metadata_bytes=8 * len(alpha) + 12,
                       statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest())
            report["metadata"].append(rec)
            prepared[wi] = metadata
        metadata = prepared[wi]
        modes, stored = [], {}
        for previous in dc["readouts"][2]["modes"]:
            kind = previous["format"]
            codes = saved[kind + "_codes"]
            if kind == "fp32":
                decoded = codes.copy()
            elif kind == "bf16":
                decoded = (codes.astype(np.uint32) << 16).view(np.float32)
            else:
                decoded = np.concatenate([np.ldexp(codes[first:first + 256].astype(np.float32), int(step))
                                          for first, step in zip(range(0, k, 256), saved[kind + "_steps"], strict=True)])
            rho = np.array([0 if int(v) == -32768 else 2. ** int(v) for v in saved[kind + "_rho_exponents"]], dtype=np.float32)
            rows, final = [], []
            totals = {name: F() for name in ("raw_native", "phase1_finite", "backend_finite", "guarded_finite", "native_projection_oracle")}
            counts, work = Counter(), Counter()
            for i in range(m):
                served, decision = correct(error[i], q[i], decoded, rho, b, low[i], metadata)
                assert decision["phase1_coefficient"] == previous["rows"][i]["coefficient"]
                controls = {"raw_native": low[i], "phase1_finite": epilogue(low[i], b, decision["phase1_coefficient"]),
                            "backend_finite": epilogue(low[i], b, decision["proposed_coefficient"]), "guarded_finite": served}
                values = {name: sse(v, reference[i], unit + wu) for name, v in controls.items()}
                h, hu = exact_errors(low[i], reference[i], unit + wu)
                cross = sum(F(a) * F(2) ** hu * F(float(v)) for a, v in zip(h, b, strict=True))
                t = F(desc["norm_squared"])
                values["native_projection_oracle"] = values["raw_native"] - cross * cross / t
                assert values["native_projection_oracle"] >= 0 and values["guarded_finite"] <= values["raw_native"]
                for name, v in values.items(): totals[name] += v
                counts[decision["status"]] += 1
                counts["improved" if values["guarded_finite"] < values["raw_native"] else "tied"] += 1
                counts["phase1_harmed"] += values["phase1_finite"] > values["raw_native"]
                counts["backend_harmed"] += values["backend_finite"] > values["raw_native"]
                work.update(decision["work"])
                rows.append(dict(row=i, **decision, sse={name: str(v) for name, v in values.items()}))
                final.append(served)
                count += 1
            stored[kind] = np.stack(final)
            modes.append(dict(format=kind, counts=dict(counts), work=dict(work), totals={name: aggregate_record(v) for name, v in totals.items()}, rows=rows))
            family = families.setdefault(spec["family"], {}).setdefault(kind, {name: F() for name in totals})
            for name, v in totals.items(): family[name] += v
        filename = f"case{spec['index']:02d}.npz"
        np.savez_compressed(args.output / filename, **stored)
        report["cases"].append(dict(index=spec["index"], family=spec["family"], shape=[m, k, n], weight_index=wi,
                                    source_unit=unit, weight_unit=wu, modes=modes, statistics=filename,
                                    statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest()))
        save_report(args.output / "report.json", report)
    assert count == 1056
    report.update(status="complete", row_format_cases=count,
                  families={f: {kind: {name: aggregate_record(v) for name, v in values.items()} for kind, values in entries.items()} for f, entries in families.items()},
                  descriptive_sse_over_raw_native={f: {kind: {name: float(v / values["raw_native"]) for name, v in values.items()} for kind, values in entries.items()} for f, entries in families.items()})
    save_report(args.output / "report.json", report)
    print(json.dumps(report["descriptive_sse_over_raw_native"]), flush=True)
    for _, z, _ in opened.values(): z.close()


if __name__ == "__main__":
    main()
