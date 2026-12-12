"""Independent FP32 decisions, exact backend/epilogue bounds and output words."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from array_evidence_audit import array_identity
from audit_compact_dual_observer import replay_observer, upper_sum
from audit_full_operator_geometry import load_tensor, prepare
from audit_native_generic_gate import Replay, encode, gamma
from audit_useful_product_geometry import source_terms


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "2026-12-11-full-output-inputs": "a299aaf859d1815cb171db6e3f75cf2ef9929805d1cd0ed5e66b55644fddd3a5",
    "2026-12-12-coupled-ingress-opportunity": "6988af6524c80457c99f8dc2c5d55338ac7ffd95fb8ed82e608fffcaedaaf5c0",
    "2026-12-12-useful-product-output": "e41c175d4bda4a23ec3c2faca1ef4fa398048c41c844cdb5f5c26b5a50e750b8",
    "2026-12-12-native-generic-gate": "065f0cf9aa94b87f6ebf655c9f8353b9e11c236c55b901aaf5e4921ead530c07",
    "2026-12-12-compact-dual-observer": "0194c9c4980b293827784b9b736b9289562156384510b50221c94c6d6aa0e9d7",
}


def load(name):
    p = ROOT / "reports/statistics" / name
    manifest = json.loads((p / "manifest.json").read_text())
    raw = (p / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == PARENTS[name] == manifest["capsule_sha256"]
    z = zipfile.ZipFile(io.BytesIO(raw))
    assert set(z.namelist()) == set(manifest["members"])
    assert all(sha256(z.read(k)).hexdigest() == h for k, h in manifest["members"].items())
    report = json.loads(gzip.decompress(z.read("report.json.gz")) if "report.json.gz" in z.namelist() else z.read("report.json")) if "report.json" in z.namelist() or "report.json.gz" in z.namelist() else manifest
    return manifest, z, report


def arrays(z, name):
    with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as a:
        return {key: a[key].copy() for key in a.files}


def binary32_terms(values):
    terms = []
    for word in np.asarray(values, dtype=np.float32).view(np.uint32).tolist():
        sign = -1 if word >> 31 else 1
        exponent, fraction = (word >> 23) & 255, word & ((1 << 23) - 1)
        assert exponent != 255
        terms.append((sign * ((1 << 23) + fraction), exponent - 150) if exponent else (sign * fraction, -149))
    return terms


def errors(values, reference, unit):
    terms = binary32_terms(values)
    common = min([unit] + [e for v, e in terms if v])
    return [(v << (e - common) if v else 0) - (int(y) << (unit - common))
            for (v, e), y in zip(terms, reference, strict=True)], common


def square_error(values, reference, unit):
    a, e = errors(values, reference, unit)
    return F(sum(v * v for v in a)) * F(2) ** (2 * e)


def output_replay(z, b, c):
    if c == 0:
        return z.copy()
    return np.array([np.float32(np.float32(v) - np.float32(np.float32(c) * np.float32(d)))
                     for v, d in zip(z, b, strict=True)], dtype=np.float32)


def decision(e, q, decoded, radii, b, z, metadata):
    base = replay_observer(e, decoded, radii, metadata["norm_upper"])
    r = Replay()
    bounds = [np.float32(0) for _ in range(3)]
    r.work["additional_source_operand_bytes"] += e.nbytes + q.nbytes
    for j, first in enumerate(range(0, len(e), 256)):
        ee, qq = upper_sum(np.abs(e[first:first + 256]), r), upper_sum(np.abs(q[first:first + 256]), r)
        r.work["additional_group_metadata_bytes"] += 8
        for k, (a, v) in enumerate(((metadata["beta"][j], ee), (metadata["beta"][j], qq), (metadata["alpha"][j], qq))):
            bounds[k] = r.primitive("add", bounds[k], r.primitive("mul", a, v))
    eta1, etab = [r.primitive("mul", metadata["merge_gamma"], v) for v in bounds[1:]]
    h1 = r.primitive("add", bounds[0], eta1)
    radius = r.primitive("add", base["radius"], etab)
    estimate = np.float32(base["estimate"])
    r.work["compare"] += 1
    c = margin = np.float32(0)
    if abs(estimate) > radius:
        margin = np.nextafter(np.float32(abs(estimate) - radius), np.float32(-math.inf))
        r.work.update(sub=1, ulp_step=1)
        c = np.copysign(r.primitive("div", margin, metadata["norm_upper"], up=False), estimate)
    eta = lhs = rhs = zmax = np.float32(0)
    passed = False
    if c != 0:
        zmax = max(abs(v) for v in z)
        r.work["output_max_operand_bytes"] += z.nbytes
        r.work["compare"] += len(z) - 1
        u = F(1, 2 ** 24)
        eta = r.primitive("add", r.primitive("mul", np.float32(u), zmax),
                          r.primitive("mul", r.primitive("mul", encode(2 * u + u * u), abs(c)), metadata["b_inf_upper"]))
        c2 = r.primitive("mul", r.primitive("mul", abs(c), abs(c)), metadata["norm_upper"])
        cross = r.primitive("mul", r.primitive("mul", np.float32(2), eta),
                            r.primitive("add", h1, r.primitive("mul", abs(c), metadata["b_l1_upper"])))
        epi2 = r.primitive("mul", np.float32(len(z)), r.primitive("mul", eta, eta))
        lhs = r.primitive("add", r.primitive("add", c2, cross), epi2)
        rhs = r.primitive("mul", np.float32(2), r.primitive("mul", abs(c), margin, up=False), up=False)
        r.work["compare"] += 1
        passed = bool(lhs <= rhs)
    actual_c = c if passed else np.float32(0)
    served = output_replay(z, b, actual_c)
    if passed:
        r.work.update(epilogue_mul=len(z), epilogue_sub=len(z), epilogue_output_read_bytes=z.nbytes,
                      epilogue_direction_read_bytes=b.nbytes, epilogue_output_write_bytes=served.nbytes)
    record = dict(phase1_coefficient=base["coefficient"], estimate=base["estimate"], source_radius=base["radius"],
                  backend_l1_radius=float(eta1), backend_dual_radius=float(etab), error_l1_upper=float(h1),
                  radius=float(radius), margin=float(margin), proposed_coefficient=float(c), coefficient=float(actual_c),
                  output_max=float(zmax), epilogue_radius=float(eta), guard_lhs=float(lhs), guard_rhs=float(rhs),
                  status="served" if passed else "backend_zero" if c == 0 else "epilogue_rejected",
                  work=dict(Counter(base["work"]) + r.work), added_work=dict(r.work))
    return served, record


def encoded(v):
    return dict(numerator_hex=hex(v.numerator), denominator_hex=hex(v.denominator))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    raw = (args.directory / "report.json").read_bytes()
    report = json.loads(raw)
    assert report["status"] == "complete" and report["parents"] == PARENTS and report["bits"] == 8
    assert report["formats"] == ["fp32", "bf16", "int8"] and not report["runtime_reference_output"]
    assert report["receiving_products_reused_not_recomputed"] and not report["custom_device_network_or_energy_validated"]
    assert report["epilogue"] == "FP32 multiply then FP32 subtract; zero bypass"
    for name, h in report["source_sha256"].items(): assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == h
    opened = {name: load(name) for name in PARENTS}
    inputs, iz, _ = opened["2026-12-11-full-output-inputs"]
    _, cz, coupled = opened["2026-12-12-coupled-ingress-opportunity"]
    _, oz, output_report = opened["2026-12-12-useful-product-output"]
    _, nz, native = opened["2026-12-12-native-generic-gate"]
    _, dz, dual = opened["2026-12-12-compact-dual-observer"]
    assert report["parameters"] == native["parameters"] == dual["parameters"]
    assert len(report["cases"]) == len(inputs["cases"]) == len(coupled["cases"]) == len(output_report["cases"]) == len(native["cases"]) == len(dual["cases"]) == 8
    assert len(report["metadata"]) == 4
    compiled, families = {}, {}
    count = words = 0
    for case, spec, old, output, nc, dc in zip(report["cases"], inputs["cases"], coupled["cases"], output_report["cases"], native["cases"], dual["cases"], strict=True):
        assert case["index"] == spec["index"] == old["index"] == output["index"] == nc["index"] == dc["index"]
        m, k, n = old["shape"]
        unit, wu, wi = output["source_unit"], output["weight_unit"], spec["weight_index"]
        assert case["shape"] == [m, k, n] and case["source_unit"] == unit and case["weight_unit"] == wu and case["weight_index"] == wi and case["family"] == spec["family"]
        source = np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False)
        terms, identity = source_terms(source.tobytes(), (m, k))
        assert identity == spec["baseline_source_identity"]
        flat = [v * 2 ** (e - unit) if v else 0 for v, e in terms]
        integers = np.array(flat, dtype=np.int64).reshape(m, k)
        x = np.ldexp(integers.astype(float), unit).astype(np.float32)
        grids = arrays(cz, old["statistics"])["source_exponents"][2]
        qi = integers.copy()
        for i in range(m):
            for j, first in enumerate(range(0, k, 256)):
                step = 1 << (int(grids[i, j]) - unit)
                qi[i, first:first + 256] = [round(F(int(v), step)) * step for v in integers[i, first:first + 256]]
        q = np.ldexp(qi.astype(float), unit).astype(np.float32)
        assert array_identity(q) == nc["native_candidate_identity"]
        e = np.ldexp((qi - integers).astype(float), unit).astype(np.float32)
        np.testing.assert_array_equal(e.astype(float), q.astype(float) - x.astype(float))
        parent = arrays(oz, output["statistics"])
        reference, exact_low = parent["reference"], parent["products"][2]
        low = arrays(nz, nc["statistics"])["low_output"]
        d = next(v for v in dual["metadata"] if v["weight_index"] == wi)
        sd = arrays(dz, d["statistics"])
        b = sd["b"]
        if wi not in compiled:
            record = next(v for v in report["metadata"] if v["weight_index"] == wi)
            original = load_tensor(args.transient_cache, inputs["weight_selection"]["cases"][wi], report["parameters"]["cases"][wi], "weight")
            w, _ = prepare(original.reshape(n, k))
            assert array_identity(w) == d["fixed_weight_identity"] == old["fixed_weight_identity"]
            wi_int = np.ldexp(w, -wu).astype(np.int64)
            b_int = parent["constant"]
            np.testing.assert_array_equal(b.astype(float), np.ldexp(b_int.astype(float), wu))
            assert n * int(np.abs(wi_int).max()) * max(1, int(np.abs(b_int).max())) < 1 << 53
            aa = np.einsum("nk,n->k", np.abs(wi_int), np.abs(b_int), optimize=False)
            bb = np.abs(wi_int).sum(axis=0)
            exact = [[F(int(max(aa[first:first + 256]))) * F(2) ** (2 * wu),
                      F(int(max(bb[first:first + 256]))) * F(2) ** wu] for first in range(0, k, 256)]
            assert record["group_exact_alpha_beta"] == [[str(a), str(bv)] for a, bv in exact]
            assert record["added_numeric_metadata_bytes"] == 8 * len(exact) + 12 and record["shape"] == [n, k]
            data = (args.directory / record["statistics"]).read_bytes()
            assert sha256(data).hexdigest() == record["statistics_sha256"]
            with np.load(io.BytesIO(data), allow_pickle=False) as a: metadata = {name: a[name].copy() for name in a.files}
            expected = dict(alpha=np.array([encode(a) for a, _ in exact]), beta=np.array([encode(bv) for _, bv in exact]),
                            merge_gamma=encode(gamma(len(exact))), norm_upper=np.float32(d["norm_upper"]),
                            b_l1_upper=encode(sum(abs(F(float(v))) for v in b)), b_inf_upper=max(abs(v) for v in b))
            assert set(metadata) == set(expected)
            for key, v in expected.items(): np.testing.assert_array_equal(metadata[key], v)
            compiled[wi] = metadata
        metadata = compiled[wi]
        data = (args.directory / case["statistics"]).read_bytes()
        assert sha256(data).hexdigest() == case["statistics_sha256"]
        with np.load(io.BytesIO(data), allow_pickle=False) as a: stored = {name: a[name].copy() for name in a.files}
        assert list(stored) == report["formats"] and len(case["modes"]) == 3
        for mode, old_mode in zip(case["modes"], dc["readouts"][2]["modes"], strict=True):
            kind = mode["format"]
            assert kind == old_mode["format"] and len(mode["rows"]) == m
            codes = sd[kind + "_codes"]
            if kind == "fp32": decoded = codes.copy()
            elif kind == "bf16": decoded = (codes.astype(np.uint32) << 16).view(np.float32)
            else: decoded = np.concatenate([np.ldexp(codes[first:first + 256].astype(np.float32), int(step)) for first, step in zip(range(0, k, 256), sd[kind + "_steps"], strict=True)])
            rho = np.array([0 if int(v) == -32768 else 2. ** int(v) for v in sd[kind + "_rho_exponents"]], dtype=np.float32)
            totals = {name: F() for name in ("raw_native", "phase1_finite", "backend_finite", "guarded_finite", "native_projection_oracle")}
            counts, work = Counter(), Counter()
            for i, saved in enumerate(mode["rows"]):
                served, current = decision(e[i], q[i], decoded, rho, b, low[i], metadata)
                assert saved["row"] == i and all(saved[key] == v for key, v in current.items())
                assert current["phase1_coefficient"] == old_mode["rows"][i]["coefficient"]
                assert served.tobytes() == stored[kind][i].tobytes()
                values_array = dict(raw_native=low[i], phase1_finite=output_replay(low[i], b, current["phase1_coefficient"]),
                                    backend_finite=output_replay(low[i], b, current["proposed_coefficient"]), guarded_finite=served)
                values = {name: square_error(v, reference[i], unit + wu) for name, v in values_array.items()}
                hs, he = errors(low[i], reference[i], unit + wu)
                xs, xe = errors(low[i], exact_low[i], unit + wu)
                h = [F(v) * F(2) ** he for v in hs]
                xi = [F(v) * F(2) ** xe for v in xs]
                cross = sum(a * F(float(v)) for a, v in zip(h, b, strict=True))
                assert sum(abs(v) for v in xi) <= F(current["backend_l1_radius"])
                assert abs(sum(v * F(float(dv)) for v, dv in zip(xi, b, strict=True))) <= F(current["backend_dual_radius"])
                assert sum(abs(v) for v in h) <= F(current["error_l1_upper"])
                estimate, radius = F(current["estimate"]), F(current["radius"])
                assert estimate - radius <= cross <= estimate + radius
                cc = F(current["proposed_coefficient"])
                if cc:
                    r = [F(float(a)) - F(float(z)) + cc * F(float(dv)) for a, z, dv in zip(values_array["backend_finite"], low[i], b, strict=True)]
                    assert max(abs(v) for v in r) <= F(current["epilogue_radius"])
                t = F(d["norm_squared"])
                values["native_projection_oracle"] = values["raw_native"] - cross * cross / t
                if current["status"] == "served":
                    eta = F(current["epilogue_radius"])
                    upper = cc * cc * F(float(metadata["norm_upper"])) + 2 * eta * (F(current["error_l1_upper"]) + abs(cc) * F(float(metadata["b_l1_upper"]))) + n * eta * eta
                    assert upper <= 2 * min(cc * (estimate - radius), cc * (estimate + radius))
                assert values["guarded_finite"] <= values["raw_native"] and values["native_projection_oracle"] >= 0
                assert saved["sse"] == {name: str(v) for name, v in values.items()}
                for name, v in values.items(): totals[name] += v
                counts[current["status"]] += 1
                counts["improved" if values["guarded_finite"] < values["raw_native"] else "tied"] += 1
                counts["phase1_harmed"] += values["phase1_finite"] > values["raw_native"]
                counts["backend_harmed"] += values["backend_finite"] > values["raw_native"]
                work.update(current["work"])
                count += 1; words += n
            assert mode["counts"] == dict(counts) and mode["work"] == dict(work) and mode["totals"] == {name: encoded(v) for name, v in totals.items()}
            f = families.setdefault(spec["family"], {}).setdefault(kind, {name: F() for name in totals})
            for name, v in totals.items(): f[name] += v
    assert count == report["row_format_cases"] == 1056
    assert report["families"] == {f: {kind: {name: encoded(v) for name, v in values.items()} for kind, values in entries.items()} for f, entries in families.items()}
    assert report["descriptive_sse_over_raw_native"] == {f: {kind: {name: float(v / values["raw_native"]) for name, v in values.items()} for kind, values in entries.items()} for f, entries in families.items()}
    audit = dict(status="passed", row_format_cases=count, corrected_output_words=words,
                 report_sha256=sha256(raw).hexdigest(), auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)
    for _, z, _ in opened.values(): z.close()


if __name__ == "__main__":
    main()
