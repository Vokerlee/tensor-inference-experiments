"""Independent exact-midpoint/rectangle audit; imports no candidate modules."""

import argparse
from array import array
import ast
from bisect import bisect_left
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import resource
import struct
import sys
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/packed-source-applicability-20261215"
PROTOCOL_SHA = "37c50692f7b85a495e6795f32d4bd45ecbd4c49b7271494891981b34de5a6a2c"
REC = struct.Struct("<IHB")
HDR = struct.Struct("<IIHBI32s")
PAIRS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


@lru_cache(maxsize=16384)
def value(word):
    e, m = (word >> 23) & 255, word & 0x7FFFFF
    if e == 255:
        raise ValueError("nonfinite word")
    q = F(m, 1 << 149) if not e else F((1 << 23) + m) * F(2) ** (e - 150)
    return -q if word >> 31 else q


def bits(number, *, ceiling=False):
    sign = 0x80000000 if number < 0 else 0
    x = abs(number)
    if not x:
        return sign
    try:
        w = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    except OverflowError:
        return sign | 0x7F800000
    if w >= 0x7F800000:
        return sign | w
    for _ in range(4):
        q = value(w)
        if ceiling:
            if q < x:
                w += 1
            elif w and value(w - 1) >= x:
                w -= 1
            else:
                return sign | w
        else:
            lo = (q + value(w - 1)) / 2 if w else F(-1)
            hi = (q + value(w + 1)) / 2 if w < 0x7F7FFFFF else q + F(2) ** 103
            if x < lo or x == lo and w & 1:
                w -= 1
            elif x > hi or x == hi and w & 1:
                w += 1
            else:
                return sign | w
    raise ValueError("exact rounding-cell certification failed")


LEVELS = tuple(F(m, 512) if not e else F(8 + m) * F(2) ** (e - 10)
               for code in range(127) for e, m in [(code // 8, code % 8)])
WORDS = tuple(struct.unpack("<I", struct.pack("<f", float(x)))[0] for x in LEVELS)


def source_arrays(protocol):
    result = {}
    with zipfile.ZipFile(DATA / "inputs.zip") as z:
        for item in protocol["inputs"]:
            raw = z.read(item["id"] + ".npy")
            assert sha256(raw).hexdigest() == item["member_sha256"]
            assert raw[:6] == b"\x93NUMPY"
            nbytes = 2 if raw[6:8] == b"\x01\x00" else 4
            end = 8 + nbytes + int.from_bytes(raw[8:8 + nbytes], "little")
            header = ast.literal_eval(raw[8 + nbytes:end].decode().strip())
            assert header["descr"] == "<f4" and not header["fortran_order"]
            assert tuple(header["shape"]) == tuple(item["header"]["shape"])
            a = array("I", raw[end:])
            if sys.byteorder != "little":
                a.byteswap()
            result[item["id"]] = a
    return result


def rows(arrays):
    p = arrays["sana-conv-first-wide"]
    at = lambda r, c, y, x: p[36 * (1024 * r + c) + 6 * y + x]
    yield "sana_raw", ([at(r, c, y, x) for c in range(1024)]
                        for r in range(4) for y in range(6) for x in range(6)), 144, 1024
    # Independent sparse-row expression of B @ patch @ B.T, y first.
    b = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))

    def sum_words(terms):
        total = sum((value(w) for w in terms), F(0))
        return 0x80000000 if total == 0 and all(w == 0x80000000 for w in terms) else bits(total)

    def transformed():
        for yrow in b:
            for xrow in b:
                for oy, ox in ((0, 0), (0, 2), (2, 0), (2, 2)):
                    for r in range(4):
                        out = []
                        for c in range(1024):
                            terms = []
                            for x, cx in enumerate(xrow):
                                if cx:
                                    ys = [at(r, c, oy + y, ox + x) ^ (0x80000000 if cy < 0 else 0)
                                          for y, cy in enumerate(yrow) if cy]
                                    terms.append(sum_words(ys) ^ (0x80000000 if cx < 0 else 0))
                            out.append(sum_words(terms))
                        yield out
    yield "sana_f2", transformed(), 256, 1024
    for name, key, width in (("ltx_attention", "ltx-first-attention-output", 4096),
                             ("ltx_ffn", "ltx-first-ffn-last", 16384)):
        a = arrays[key]
        yield name, (a[i:i + width] for i in range(0, len(a), width)), 4, width


def empty():
    return dict(groups=0, values=0, source_bf16=0, exact_probability=0,
                target_exact=0, normalized_zero=0, target_subnormal=0,
                target_normal=0, biased=0, maximum_bias_word=0,
                invalid_groups=0, widths=[0] * 17, matching_masks=[0] * 8,
                default_quads=0, repair_only_quads=0, unmatched_quads=0,
                unbiased_default_quads=0, unbiased_after_choice_quads=0)


def classify(word, source):
    absolute = word & 0x7FFFFFFF
    i = bisect_left(WORDS, absolute)
    assert i < 127
    exact = WORDS[i] == absolute
    if exact:
        n, eligible, width, bias = 0, True, 0, 0
    else:
        x, low, high = value(absolute), LEVELS[i - 1], LEVELS[i]
        probability = (x - low) / (high - low)
        n = (65536 * probability).__floor__()
        eligible = F(n, 65536) == probability
        width = F(n, 65536).denominator.bit_length() - 1
        residual = x - low - (high - low) * F(n, 65536)
        bias = bits(residual)
        assert value(bias) == residual
    flag = width + 32 * eligible + 64 * (source % 65536 == 0)
    return n, flag, bias, exact


def compare_reference(reference, report, buffers):
    for name, expected in reference["buffers"].items():
        assert buffers[name] == expected, name
    for name in ("summaries", "inputs", "cohorts"):
        assert report[name] == reference[name], name


def verify(directory, protocol_sha, *, buffers=None, report=None, capture=False):
    assert protocol_sha == PROTOCOL_SHA
    raw = (DATA / "protocol.json").read_bytes()
    assert sha256(raw).hexdigest() == PROTOCOL_SHA
    protocol = json.loads(raw)
    report = json.loads((directory / "report.json").read_text()) if report is None else report
    buffers = ({n: (directory / n).read_bytes() for n in
                ("groups.bin", "probabilities.bin", "layouts.bin")} if buffers is None else buffers)
    assert report["status"] == "complete" and report["protocol_sha256"] == PROTOCOL_SHA
    assert report["inputs"] == [dict(id=x["id"], member_sha256=x["member_sha256"])
                                for x in protocol["inputs"]]
    for path, digest in report["source_sha256"].items():
        assert sha256((ROOT / path).read_bytes()).hexdigest() == digest
    for n, data in buffers.items():
        assert sha256(data).hexdigest() == report["output_sha256"][n]
    cursors = [0, 0, 0]
    expected_buffers = {name: bytearray() for name in buffers} if capture else None
    totals, descriptions = {}, []
    for name, source_rows, count_rows, width in rows(source_arrays(protocol)):
        descriptions.append(dict(name=name, rows=count_rows, columns=width))
        for kind in ("pot", "linear"):
            totals[name + "/" + kind] = empty()
        number_rows = 0
        for row in source_rows:
            number_rows += 1
            for first in range(0, width, 256):
                source = list(row[first:first + 256])
                length = len(source)
                source += [0] * (256 - length)
                digest = sha256(struct.pack("<256I", *source)).digest()
                maximum = max(w & 0x7FFFFFFF for w in source)
                for kind in ("pot", "linear"):
                    t = totals[name + "/" + kind]
                    t["groups"] += 1
                    t["values"] += length
                    threshold = value(maximum) / 448
                    if maximum == 0:
                        sw = 0x3F800000
                    elif kind == "linear":
                        sw = bits(threshold, ceiling=True)
                    else:
                        power = 0
                        if threshold > 1:
                            while F(2) ** power < threshold:
                                power += 1
                        else:
                            while F(2) ** (power - 1) >= threshold:
                                power -= 1
                        sw = bits(F(2) ** power)
                    assert 0 < sw < 0x7F800000, "unavailable scale must remain a refused result"
                    details, encoded, flags = [], bytearray(), []
                    for original in source:
                        nw = original if original & 0x7FFFFFFF == 0 else bits(value(original) / value(sw))
                        assert nw & 0x7FFFFFFF <= WORDS[-1]
                        n, f, bias, exact = classify(nw, original)
                        encoded.extend(REC.pack(nw, n, f))
                        flags.append(f)
                        details.append((nw, f, bias, exact))
                    max_bias = max(x[2] for x in details)
                    hdr = HDR.pack(maximum, sw, length, 0, max_bias, digest)
                    if capture:
                        expected_buffers["groups.bin"].extend(hdr)
                        expected_buffers["probabilities.bin"].extend(encoded)
                    offset = cursors[0]
                    assert buffers["groups.bin"][offset:offset + HDR.size] == hdr, (name, kind, "group", offset)
                    cursors[0] += HDR.size
                    offset = cursors[1]
                    assert buffers["probabilities.bin"][offset:offset + len(encoded)] == encoded, (name, kind, "probability", offset)
                    cursors[1] += len(encoded)
                    for nw, f, bias, exact in details:
                        a = nw & 0x7FFFFFFF
                        t["source_bf16"] += bool(f & 64)
                        t["exact_probability"] += bool(f & 32)
                        t["widths"][f & 31] += 1
                        t["target_exact"] += exact
                        t["normalized_zero"] += a == 0
                        t["target_subnormal"] += 0 < a < WORDS[8]
                        t["target_normal"] += a >= WORDS[8]
                        t["biased"] += bias != 0
                    t["maximum_bias_word"] = max(t["maximum_bias_word"], max_bias)
                    for start in range(0, 256, 4):
                        fs = flags[start:start + 4]
                        rs = [f % 32 for f in fs]
                        allowed = [all(rs[i] + rs[j] <= 16 for i, j in pairs) for pairs in PAIRS]
                        mask = sum((1 << k) * ok for k, ok in enumerate(allowed))
                        choice = next((k for k, ok in enumerate(allowed) if ok), 3)
                        expected = mask + 8 * choice
                        if capture:
                            expected_buffers["layouts.bin"].append(expected)
                        assert buffers["layouts.bin"][cursors[2]] == expected, (name, kind, "layout", cursors[2])
                        cursors[2] += 1
                        all_exact = all(f & 32 for f in fs)
                        t["matching_masks"][mask] += 1
                        t["default_quads"] += allowed[0]
                        t["repair_only_quads"] += not allowed[0] and any(allowed)
                        t["unmatched_quads"] += not any(allowed)
                        t["unbiased_default_quads"] += all_exact and allowed[0]
                        t["unbiased_after_choice_quads"] += all_exact and any(allowed)
        assert number_rows == count_rows
    assert descriptions == report["cohorts"]
    assert totals == report["summaries"], "aggregate statistics"
    assert cursors == [len(buffers[n]) for n in ("groups.bin", "probabilities.bin", "layouts.bin")]
    result = dict(groups=cursors[0] // HDR.size, coordinates=cursors[1] // REC.size,
                  quads=cursors[2], all_fields_independently_recomputed=True)
    if capture:
        reference = dict(buffers={name: bytes(data) for name, data in expected_buffers.items()},
                         summaries=totals, inputs=report["inputs"], cohorts=descriptions)
        compare_reference(reference, report, buffers)
        return result, reference
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--protocol-sha256", required=True)
    args = p.parse_args()
    started = time.monotonic()
    result = verify(args.directory, args.protocol_sha256)
    result["finite_law"] = verify_law()
    result.update(wall_seconds=time.monotonic() - started,
                  peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def verify_law():
    domains, comparisons = [], 0
    for s in range(1, 7):
        m = 1 << s
        reverse = [int(format(i, f"0{s}b")[::-1], 2) for i in range(m)]
        low_masks = [sum(1 << i for i in range(m) if reverse[i] >= m - n)
                     for n in range(m + 1)]
        for n in range(m + 1):
            a = ((1 << n) - 1) << (m - n)
            for k in range(m + 1):
                joint = (a & low_masks[k]).bit_count()
                independent = joint * m == n * k
                widths = sum(F(x, m).denominator.bit_length() - 1 for x in (n, k))
                assert independent == (widths <= s)
                assert joint * m >= n * k
                comparisons += 1
        domains.append(dict(bits=s, all_counts=m + 1))
    cases = [(4096, 4096), (256, 256), (128, 128), (1, 1), (0, 1), (65536, 1)]
    counts = [0] * len(cases)
    for u in range(65536):
        v = int(format(u, "016b")[::-1], 2)
        for i, (n, k) in enumerate(cases):
            counts[i] += u >= 65536 - n and v >= 65536 - k
    fixed = []
    for (n, k), joint in zip(cases, counts):
        widths = sum(F(x, 65536).denominator.bit_length() - 1 for x in (n, k))
        assert (joint * 65536 == n * k) == (widths <= 16)
        fixed.append(dict(counts=[n, k], joint_successes=joint,
                          covariance_numerator=joint * 65536 - n * k,
                          covariance_denominator=65536**2))
    traces = []

    def half_value(w):
        e, m = w >> 10, w & 1023
        return F(m, 1 << 24) if e == 0 else F(1024 + m) * F(2) ** (e - 25)

    for n in (1, 256, 4096):
        for u in sorted({0, 65535, 65535 - n, 65536 - n}):
            exact = F(1, 256) + F(n + u, 1 << 27)
            fma_word = bits(exact)
            assert value(fma_word) == exact  # Hence RZ also emits this exact word.
            low, high = 0, 0x7BFF
            while low < high:
                mid = (low + high + 1) // 2
                if half_value(mid) <= exact:
                    low = mid
                else:
                    high = mid - 1
            masked = low & 0xFF80
            decoded = half_value(masked) * 256
            expected = F(9, 8) if n + u >= 65536 else F(1)
            assert decoded == expected
            traces.append(dict(count=n, random=u, fma_word=fma_word,
                               half_word=low, masked_half_word=masked,
                               decoded=[decoded.numerator, decoded.denominator]))
    return dict(reduced_domains=domains, complete_probability_pairs=comparisons,
                fixed16=fixed, restricted_word_traces=traces,
                scope="Finite declared law and selected software-word cases, not a native GPU run or a general converter proof")


if __name__ == "__main__":
    main()
