"""Independent integer audit; imports no candidate, parser or proposal module."""

import argparse
import ast
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import zipfile


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/whole-receiver-scope-20261215"


def pair(word, bits):
    width, bias = (23, 127) if bits == 32 else (52, 1023)
    ebits = bits - width - 1
    field = (word >> width) & ((1 << ebits) - 1)
    if field == (1 << ebits) - 1:
        raise ValueError("nonfinite word")
    m = (word & ((1 << width) - 1)) + ((1 << width) if field else 0)
    if not m:
        return 0, 0
    e = (field if field else 1) - bias - width
    if e < 0:
        remove = min(-e, (m & -m).bit_length() - 1)
        m >>= remove
        e += remove
    if e > 0:
        m <<= e
        e = 0
    return (-m if word >> (bits - 1) else m), e


def scaled(rows):
    e = min(exponent for row in rows for _, exponent in row)
    return [[m << (exponent - e) for m, exponent in row] for row in rows], e


def rounded(m, shift):
    if shift <= 0:
        return m << -shift
    base, tail = divmod(m, 1 << shift)
    halfway = 1 << (shift - 1)
    return base + int(tail > halfway or (tail == halfway and base & 1))


def fp32(m, e):
    sign = int(m < 0) << 31
    m = abs(m)
    if not m:
        return sign
    top = m.bit_length() - 1 + e
    if top < -126:
        return sign | rounded(m, -149 - e)
    sig = rounded(m, m.bit_length() - 24)
    field = top + 127
    if sig == 1 << 24:
        sig >>= 1
        field += 1
    if field >= 255:
        raise ValueError("FP32 reconstruction overflow")
    return sign | (field << 23) | (sig - (1 << 23))


def inputs():
    manifest = json.loads((INPUT / "manifest.json").read_text())
    if sha256((INPUT / "weights.zip").read_bytes()).hexdigest() != manifest["archive_sha256"]:
        raise ValueError("input archive identity")
    payloads = {}
    with zipfile.ZipFile(INPUT / "weights.zip") as z:
        assert sorted(z.namelist()) == sorted(m["name"] for m in manifest["members"])
        for item in manifest["members"]:
            raw = z.read(item["name"])
            assert sha256(raw).hexdigest() == item["npy_sha256"] and len(raw) == item["bytes"]
            assert raw[:6] == b"\x93NUMPY" and raw[6:8] in (b"\x01\x00", b"\x02\x00")
            w = 2 if raw[6] == 1 else 4
            n = int.from_bytes(raw[8:8 + w], "little")
            assert 0 < n < 4096
            h = ast.literal_eval(raw[8 + w:8 + w + n].decode("latin1").strip())
            data = raw[8 + w + n:]
            kind = item["name"].split(".")[-2]
            assert h == {"descr": "|i1" if kind == "codes" else "<f4",
                         "fortran_order": False,
                         "shape": (768, 1, 256) if kind == "codes" else (768, 1)}
            assert sha256(data).hexdigest() == manifest["metadata"][kind + "_identity"]["sha256"]
            payloads[kind] = data
    assert manifest["shape"] == [768, 192]
    assert len(payloads["codes"]) == 196608 and len(payloads["steps"]) == 3072
    rows, restored = [], bytearray()
    for i in range(768):
        step_word = int.from_bytes(payloads["steps"][4 * i:4 * i + 4], "little")
        m, e = pair(step_word, 32)
        assert m > 0
        codes = [x if x < 128 else x - 256
                 for x in payloads["codes"][256 * i:256 * (i + 1)]]
        assert all(abs(x) <= 127 for x in codes) and not any(codes[192:])
        words = [fp32(x * m, e) for x in codes[:192]]
        restored.extend(b"".join(x.to_bytes(4, "little") for x in words))
        rows.append([pair(x, 32) for x in words])
    assert sha256(restored).hexdigest() == manifest["metadata"]["reconstructed_identity"]["sha256"]
    return scaled(rows), manifest


def outer(rows):
    k = len(rows[0])
    result = [[0] * k for _ in range(k)]
    for row in rows:
        for i in range(k):
            target, left = result[i], row[i]
            for j in range(i, k):
                target[j] += left * row[j]
    for i in range(k):
        for j in range(i):
            result[i][j] = result[j][i]
    return result


def range_bound(a):
    left, right = [], []
    for i in range(len(a)):
        radius = sum(abs(a[i][j]) for j in range(len(a)) if j != i)
        left.append(a[i][i] - radius)
        right.append(a[i][i] + radius)
    return min(left), max(right)


def packed(q):
    return [str(q.numerator), str(q.denominator)]


def scale(e):
    return Fraction(2)**e


def decode_words(rows, n, k):
    assert len(rows) == n and all(len(row) == k for row in rows)
    assert all(isinstance(x, str) and len(x) == 16
               for row in rows for x in row)
    return scaled([[pair(int(word, 16), 64) for word in row] for row in rows])


def transformed(w, q):
    return [[sum(row[i] * q[i][j] for i in range(len(q)))
             for j in range(len(q))] for row in w]


def derive(directory, protocol):
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["protocol_sha256"] == protocol
    assert metadata["format"] == "whole-receiver-scope-v1"
    assert metadata["source_commit"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    required = {"scripts/" + name + ".py" for name in (
        "whole_receiver_data", "whole_receiver_bounds", "whole_receiver_proposals",
        "probe_whole_receiver_scope", "audit_whole_receiver_scope",
        "check_whole_receiver_scope", "research_log_capsule")}
    required.add(".github/workflows/whole-receiver-scope.yml")
    assert set(metadata["source_sha256"]) == required
    for name in required:
        assert sha256((ROOT / name).read_bytes()).hexdigest() == metadata["source_sha256"][name]
    assert set(metadata["input_sha256"]) == {"README.md", "manifest.json", "weights.zip"}
    for name, digest in metadata["input_sha256"].items():
        assert sha256((INPUT / name).read_bytes()).hexdigest() == digest
    for filename, key in (("frame.json", "frame_sha256"),
                          ("panel-probes.json", "panel_probes_sha256")):
        assert sha256((directory / filename).read_bytes()).hexdigest() == metadata[key]
    frames = json.loads((directory / "frame.json").read_text())
    probes = json.loads((directory / "panel-probes.json").read_text())
    (actual, ae), manifest = inputs()
    hadamard = [[(-1)**((i & j).bit_count()) for j in range(4)] for i in range(4)]
    diagonal = [[(1 << i) if i == j else 0 for j in range(4)] for i in range(4)]
    cases = [("saved-expansion", actual, ae, 128),
             ("repeated-h4", hadamard * 2, 0, 2),
             ("repeated-diagonal", diagonal * 2, 0, 2)]
    assert set(frames) == set(probes) == {case[0] for case in cases}
    expected = []
    for name, w, we, panel_rows in cases:
        n, k = len(w), len(w[0])
        q, qe = decode_words(frames[name]["words"], k, k)
        sweeps = frames[name]["sweeps"]
        assert len(sweeps) == 8 and [r["sweep"] for r in sweeps] == list(range(8))
        assert all(0 <= r["rotations"] <= k * (k - 1) // 2 for r in sweeps)
        g, s = outer(w), outer(q)
        # Independent path: H = (WQ)^T(WQ), not Q^T(GQ).
        h = outer(transformed(w, q))
        sl, su = range_bound(s)
        hl, hu = range_bound(h)
        frame = {"s_min": str(sl), "s_max": str(su), "h_min": str(hl),
                 "h_max": str(hu), "frame_exponent": qe, "frame_accepted": sl > 0}
        if sl > 0:
            lower = max(Fraction(0), Fraction(hl, su)) * scale(2 * we)
            upper = Fraction(hu, sl) * scale(2 * we)
            values = [Fraction(h[i][i], s[i][i]) * scale(2 * we) for i in range(k)]
            frame.update({"lambda_lower": packed(lower), "lambda_upper": packed(upper),
                          "lambda_min_upper": packed(min(values)),
                          "lambda_max_lower": packed(max(values)),
                          "condition_upper": packed(upper / lower) if lower else None})
        records, lo_total, hi_total = [], Fraction(), Fraction()
        assert len(probes[name]) == n // panel_rows
        for p, begin in enumerate(range(0, n, panel_rows)):
            block = w[begin:begin + panel_rows]
            gp = outer(block)
            v, _ = decode_words(probes[name][p], 2, k)
            losses = []
            for vec in v:
                denominator = sum(x * x for x in vec)
                assert denominator
                numerator = sum(sum(a * b for a, b in zip(row, vec, strict=True))**2 for row in block)
                losses.append(Fraction(numerator, denominator) * scale(2 * we))
            lo, hi = max(losses), Fraction(range_bound(gp)[1]) * scale(2 * we)
            assert 0 <= lo <= hi
            lo_total += lo
            hi_total += hi
            records.append({"panel": p, "row_begin": begin,
                            "row_end": min(begin + panel_rows, n),
                            "lambda_max_lower": packed(lo), "lambda_max_upper": packed(hi)})
        strict = sl > 0 and upper < lo_total
        record = {"case": name, "n": n, "k": k, "panel_rows": panel_rows,
                  "panels": records, "weight_exponent": we, "frame": frame,
                  "gram_integer_sha256": sha256(json.dumps(g, separators=(",", ":")).encode()).hexdigest(),
                  "trace": packed(Fraction(sum(g[i][i] for i in range(k))) * scale(2 * we)),
                  "sum_panel_lower": packed(lo_total), "sum_panel_upper": packed(hi_total),
                  "strict_global_envelope_gain": strict,
                  "unit_source_sse_budget_witness": packed((upper + lo_total) / 2) if strict else None,
                  "offline_gram_product_terms": n * k * (k + 1) // 2,
                  "native_ledger": None}
        if name != "saved-expansion":
            target = [8] * 4 if name == "repeated-h4" else [2, 8, 32, 128]
            assert g == [[target[i] if i == j else 0 for j in range(k)] for i in range(k)]
            assert sl > 0 and lower <= min(target) <= max(target) <= upper
        else:
            record["native_ledger"] = {
                "scope": "conditional geometry only; native coefficient admission not established",
                "rows": 1, "output_panels": (n + 127) // 128,
                "bf16_row_issues": ((k + 127) // 128) * ((n + 127) // 128),
                "fp8_row_issues": ((k + 255) // 256) * ((n + 127) // 128),
                "bf16_padded_rhs_bytes": 2 * ((k + 127) // 128) * 128 * n,
                "fp8_padded_rhs_bytes": ((k + 255) // 256) * 256 * n,
                "raw_bf16_lhs_bytes": 2 * k, "fp8_padded_lhs_bytes": ((k + 255) // 256) * 256,
                "argument_memory_bytes": 2 * 1024**2, "result_memory_bytes": 2 * 1024**2,
                "output_vector_bytes": 4 * 128, "general_memory_on_chip_bytes": 64 * 1024**2}
        expected.append(record)
    return {"format": "whole-receiver-scope-v1", "status": "COMPLETE", "cases": expected,
            "reconstructed_sha256": manifest["metadata"]["reconstructed_identity"]["sha256"],
            "scope": "exact-real squared receiving error for stored reconstructed W8; no activation, task, native timing or energy result"}


def verify(report, expected):
    if report != expected:
        raise ValueError("complete independent receiver record mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    expected = derive(args.directory, args.protocol_sha256)
    verify(json.loads((args.directory / "report.json").read_text()), expected)
    result = {"status": "PASS", "cases": len(expected["cases"]),
              "independent_path": "manual integer FP32 rounding; H=(WQ)^T(WQ)",
              "protocol_sha256": args.protocol_sha256}
    (args.directory / "audit.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
