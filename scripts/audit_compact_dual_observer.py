"""Independent prepared-word, FP32 tree and exact source-functional replay."""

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
from audit_full_operator_geometry import load_tensor, prepare
from audit_native_generic_gate import Replay, encode, gamma
from audit_useful_product_geometry import source_terms
from audit_useful_product_output import gram_sse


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
    raw = (folder / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"] == PARENTS[name]
    z = zipfile.ZipFile(io.BytesIO(raw))
    assert set(z.namelist()) == set(manifest["members"])
    assert all(sha256(z.read(k)).hexdigest() == v for k, v in manifest["members"].items())
    return manifest, z


def document(z):
    return json.loads(gzip.decompress(z.read("report.json.gz")) if "report.json.gz" in z.namelist() else z.read("report.json"))


def tree(values, replay):
    a = np.asarray(values, dtype=np.float32)
    size = len(a)
    replay.work["reduction_input_read_bytes"] += 4 * size
    length = size
    while length > 1:
        replay.work["add"] += length // 2
        replay.work["reduction_scratch_read_bytes"] += 4 * length
        length = (length + 1) // 2
        replay.work["reduction_scratch_write_bytes"] += 4 * length
    level = np.pad(a, (0, (1 << (size - 1).bit_length()) - size))
    while len(level) > 1:
        level = level.reshape(-1, 2).sum(axis=1, dtype=np.float32)
    return np.float32(0) if level[0] == 0 else level[0]


def upper_sum(values, replay, product_depth=0):
    depth = product_depth + (len(values) - 1).bit_length()
    return replay.primitive("div", tree(values, replay), encode(1 - gamma(depth), False))


def replay_observer(error, decoded, radii, norm_upper):
    replay = Replay()
    p = np.float32(error * decoded)
    replay.work.update(mul=len(error), source_error_read_bytes=error.nbytes, decoded_dual_operand_bytes=decoded.nbytes)
    z = tree(p, replay)
    absolute = upper_sum(np.abs(p), replay, 1)
    rdot = replay.primitive("mul", encode(gamma(1 + (len(error) - 1).bit_length())), absolute)
    rmeta = np.float32(0)
    for j, first in enumerate(range(0, len(error), 256)):
        l1 = upper_sum(np.abs(error[first:first + 256]), replay)
        rmeta = replay.primitive("add", rmeta, replay.primitive("mul", radii[j], l1))
    radius = replay.primitive("add", rmeta, rdot)
    replay.work["compare"] += 1
    c = np.float32(0)
    if abs(z) > radius and norm_upper > 0:
        lower = np.nextafter(np.float32(abs(z) - radius), np.float32(-math.inf))
        replay.work.update(sub=1, ulp_step=1)
        c = np.copysign(replay.primitive("div", lower, norm_upper, up=False), z)
    return dict(estimate=float(z), radius=float(radius), dot_radius=float(rdot),
                metadata_radius=float(rmeta), coefficient=float(c), work=dict(replay.work))


def encoded(value):
    return dict(numerator_hex=hex(value.numerator), denominator_hex=hex(value.denominator))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    raw_report = (args.directory / "report.json").read_bytes()
    report = json.loads(raw_report)
    assert report["status"] == "complete" and report["parents"] == PARENTS and report["formats"] == ["fp32", "bf16", "int8"]
    assert report["observer_has_no_reference_output"] and report["scalar_observation_and_coefficient_are_fp32"]
    assert report["receiving_product_and_output_epilogue_are_ideal"] and not report["native_backend_final_network_and_energy_validated"]
    for name, value in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == value
    opened = {name: capsule(name) for name in PARENTS}
    inputs, iz = opened["2026-12-11-full-output-inputs"]
    cz, oz, pz, nz = [opened[name][1] for name in list(PARENTS)[1:]]
    coupled, outputs, projection, native = map(document, (cz, oz, pz, nz))
    assert report["parameters"] == native["parameters"]
    assert len(report["cases"]) == len(inputs["cases"]) == len(coupled["cases"]) == len(outputs["cases"]) == len(projection["cases"]) == 8
    metadata = {r["weight_index"]: r for r in report["metadata"]}
    assert len(metadata) == 4
    compiled, families = {}, {}
    count = entries = 0
    for case, spec, old, output, oracle in zip(report["cases"], inputs["cases"], coupled["cases"], outputs["cases"], projection["cases"], strict=True):
        assert case["index"] == spec["index"] == old["index"] == output["index"] == oracle["index"]
        assert case["family"] == spec["family"] and case["shape"] == old["shape"] == output["shape"]
        m, k, n = case["shape"]
        unit, wu, wi = output["source_unit"], output["weight_unit"], spec["weight_index"]
        assert case["source_unit"] == unit and case["weight_index"] == wi
        source = np.load(io.BytesIO(iz.read(spec["source"])), allow_pickle=False)
        terms, identity = source_terms(source.tobytes(), (m, k))
        assert case["source_identity"] == spec["baseline_source_identity"] == identity
        flat = [value * 2 ** (exponent - unit) if value else 0 for value, exponent in terms]
        xi = [flat[i * k:(i + 1) * k] for i in range(m)]
        with np.load(io.BytesIO(oz.read(output["statistics"])), allow_pickle=False) as arrays:
            reference, products, b_int = [arrays[name].copy() for name in ("reference", "products", "constant")]
        with np.load(io.BytesIO(cz.read(old["statistics"])), allow_pickle=False) as arrays:
            grids = arrays["source_exponents"].tolist()
        if wi not in compiled:
            desc = metadata[wi]
            assert desc["shape"] == [n, k] and desc["weight_unit"] == wu
            original = load_tensor(args.transient_cache, inputs["weight_selection"]["cases"][wi], report["parameters"]["cases"][wi], "weight")
            w, exponents = prepare(original.reshape(n, k))
            assert min(exponents) == wu and array_identity(w) == desc["fixed_weight_identity"] == old["fixed_weight_identity"]
            integer_w = np.ldexp(w, -wu).astype(np.int64)
            bound = n * int(np.abs(integer_w).max()) * int(np.abs(b_int).max())
            assert bound == desc["preparation_int64_absolute_bound"] < 1 << 53
            gint = np.einsum("nk,n->k", integer_w, b_int, optimize=False)
            g = np.ldexp(gint.astype(float), 2 * wu)
            data = (args.directory / desc["statistics"]).read_bytes()
            assert sha256(data).hexdigest() == desc["statistics_sha256"]
            with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
                a = {name: arrays[name].copy() for name in arrays.files}
            np.testing.assert_array_equal(a["g_exact_int"], gint)
            np.testing.assert_array_equal(a["b"].astype(float), np.ldexp(b_int.astype(float), wu))
            t = F(sum(int(v) ** 2 for v in b_int)) * F(2) ** (2 * wu)
            assert desc["norm_squared"] == str(t) and desc["norm_upper"] == float(encode(t))
            variants = {}
            for kind in report["formats"]:
                codes, steps, rho_exp = [a[kind + suffix] for suffix in ("_codes", "_steps", "_rho_exponents")]
                if kind == "fp32":
                    assert codes.dtype == np.dtype("float32") and not len(steps)
                    np.testing.assert_array_equal(codes, g.astype(np.float32))
                    decoded = codes.copy()
                elif kind == "bf16":
                    words = g.astype(np.float32).view(np.uint32)
                    expected = ((words + 32767 + ((words >> 16) & 1)) >> 16).astype(np.uint16)
                    np.testing.assert_array_equal(codes, expected)
                    decoded = (codes.astype(np.uint32) << 16).view(np.float32)
                    assert codes.dtype == np.dtype("uint16") and not len(steps)
                else:
                    assert codes.dtype == np.dtype("int8") and len(steps) == math.ceil(k / 256)
                    decoded = np.empty(k, dtype=np.float32)
                    for j, first in enumerate(range(0, k, 256)):
                        step = int(steps[j])
                        maximum = float(np.abs(g[first:first + 256]).max())
                        assert (maximum == 0 and step == 0) or math.ldexp(127., step - 1) < maximum <= math.ldexp(127., step)
                        expected = np.rint(np.ldexp(g[first:first + 256], -step)).astype(np.int8)
                        np.testing.assert_array_equal(codes[first:first + 256], expected)
                        decoded[first:first + 256] = np.ldexp(codes[first:first + 256].astype(np.float32), step)
                decoded_int = np.ldexp(decoded.astype(float), -2 * wu).astype(np.int64)
                np.testing.assert_array_equal(decoded_int.astype(float), np.ldexp(decoded.astype(float), -2 * wu))
                rho = []
                for j, first in enumerate(range(0, k, 256)):
                    error = max(abs(int(v) - int(d)) for v, d in zip(gint[first:first + 256], decoded_int[first:first + 256], strict=True))
                    exponent = int(rho_exp[j])
                    if not error:
                        assert exponent == -32768
                        rho.append(np.float32(0))
                    else:
                        exact = F(error) * F(2) ** (2 * wu)
                        assert F(2) ** (exponent - 1) < exact <= F(2) ** exponent
                        rho.append(np.float32(math.ldexp(1., exponent)))
                expected_bytes = codes.nbytes + steps.nbytes + rho_exp.nbytes + a["b"].nbytes + 8
                assert desc["formats"][kind] == dict(proposed_numeric_metadata_bytes=expected_bytes, dual_codes_bytes=codes.nbytes, scale_bytes=steps.nbytes, error_header_bytes=rho_exp.nbytes)
                variants[kind] = decoded, decoded_int, np.asarray(rho, dtype=np.float32)
            compiled[wi] = gint, t, desc["norm_upper"], variants
        gint, t, upper, variants = compiled[wi]
        assert unit + 2 * wu >= -126
        for bi, readout in enumerate(case["readouts"]):
            assert readout["bits"] == [4, 6, 8][bi] and len(readout["modes"]) == 3
            error_int = []
            for i, original in enumerate(xi):
                row = []
                for first in range(0, k, 256):
                    step = 2 ** (int(grids[bi][i][first // 256]) - unit)
                    row.extend(round(F(value, step)) * step - value for value in original[first:first + 256])
                error_int.append(row)
            for mode in readout["modes"]:
                kind = mode["format"]
                decoded, decoded_int, rho = variants[kind]
                totals, counters, work = {name: F() for name in ("raw", "oracle", "corrected")}, dict(active=0, improved=0, harmed=0, tied=0), Counter()
                assert len(mode["rows"]) == m
                for i, saved in enumerate(mode["rows"]):
                    assert saved["row"] == i
                    e = np.ldexp(np.asarray(error_int[i], dtype=float), unit).astype(np.float32)
                    observed = replay_observer(e, decoded, rho, np.float32(upper))
                    assert all(saved[name] == value for name, value in observed.items())
                    multiplier = F(2) ** (unit + 2 * wu)
                    truth = F(sum(int(v) * int(g) for v, g in zip(error_int[i], gint, strict=True))) * multiplier
                    approximate = F(sum(int(v) * int(g) for v, g in zip(error_int[i], decoded_int, strict=True))) * multiplier
                    z, radius, c = [F(observed[name]) for name in ("estimate", "radius", "coefficient")]
                    assert saved["exact_cross"] == str(truth)
                    assert abs(z - approximate) <= F(observed["dot_radius"])
                    assert abs(approximate - truth) <= F(observed["metadata_radius"])
                    assert z - radius <= truth <= z + radius
                    assert c * c * t <= 2 * min(c * (z - radius), c * (z + radius))
                    ci = c * F(2) ** (-unit)
                    corrected = gram_sse(reference[i], products[bi, i], b_int, [0] * n, (0, ci, 0)) * F(2) ** (2 * (unit + wu))
                    raw = F(output["readouts"][bi]["rows"][i]["sse"]["raw"])
                    ideal = F(oracle["readouts"][bi]["rows"][i]["sse"]["projected"])
                    assert ideal <= corrected <= raw
                    values = dict(raw=raw, oracle=ideal, corrected=corrected)
                    assert saved["sse"] == {name: str(v) for name, v in values.items()}
                    for name, value in values.items():
                        totals[name] += value
                    counters["active"] += c != 0
                    counters["improved" if corrected < raw else "harmed" if corrected > raw else "tied"] += 1
                    work.update(observed["work"])
                    count += 1
                    entries += n
                assert all(mode[name] == value for name, value in counters.items())
                assert mode["work"] == dict(work) and mode["totals"] == {name: encoded(v) for name, v in totals.items()}
                family = families.setdefault(spec["family"], {}).setdefault(str(readout["bits"]), {}).setdefault(kind, {name: F() for name in totals})
                for name, value in totals.items():
                    family[name] += value
    assert count == report["row_bit_format_cases"] == 3168
    assert report["families"] == {f: {b: {kind: {name: encoded(v) for name, v in totals.items()} for kind, totals in modes.items()} for b, modes in entries.items()} for f, entries in families.items()}
    assert report["descriptive_sse_over_raw"] == {f: {b: {kind: {name: float(v / totals["raw"]) if totals["raw"] else None for name, v in totals.items()} for kind, totals in modes.items()} for b, modes in entries.items()} for f, entries in families.items()}
    audit = dict(status="passed", row_bit_format_cases=count, rational_corrected_entries=entries,
                 report_sha256=sha256(raw_report).hexdigest(), auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)
    for _, archive in opened.values():
        archive.close()


if __name__ == "__main__":
    main()
