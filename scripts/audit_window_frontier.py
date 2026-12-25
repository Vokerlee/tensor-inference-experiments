"""Second check of the spatial certificate using separate arithmetic.

Share the pinned range transport. Independently parse the FP32 payload,
cast the filters, check integer determinants and build alternative intervals.
The input probes are checked without evaluating a transcendental function.
"""

from fractions import Fraction as Q
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct

from check_trained_rgb import read_range


def check(ok, *args):
    if not ok:
        raise AssertionError(args)


def unpack(name, n, header, offset, local, digests):
    desc = header["decoder.up_blocks.3.resnets.2.conv2." + name]
    a, b = desc["data_offsets"]
    check(b - a == 4 * n and desc["dtype"] == "F32", name)
    # Different range subdivision from the producer.
    raw = b"".join(
        read_range(offset + pos, min(b - pos, 384 * 1024), local)
        for pos in range(a, b, 384 * 1024)
    )
    check(digests[name] == hashlib.sha256(raw).hexdigest(), name)
    return struct.unpack(f"<{n}f", raw)


def nearest32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def verify_weights(cert, local):
    digests = cert["source"]["sha256"]
    size = int.from_bytes(read_range(0, 8, local), "little")
    packet = read_range(8, size, local)
    check(hashlib.sha256(packet).hexdigest() == digests["header"], "header")
    header = json.loads(packet)
    weights = unpack("weight", 128 * 1152, header, 8 + size, local, digests)
    biases = unpack("bias", 128, header, 8 + size, local, digests)
    rows, scales = [], []
    for row in itertools.batched(weights, 1152):
        peak = max(abs(min(row)), max(row))
        scale = nearest32(peak / 127)
        # Exact ratio must be in the binary32 cell. If it is on a tie, the
        # low bit of the significand of the chosen value must be zero.
        u = int.from_bytes(struct.pack("<f", scale), "little")
        neighbors = [struct.unpack("<f", v.to_bytes(4, "little"))[0] for v in (u-1, u+1)]
        for other in neighbors:
            here = abs(Q(peak) - 127 * Q(scale))
            there = abs(Q(peak) - 127 * Q(other))
            check(here < there or (here == there and u % 2 == 0), "scale")
        quantized = []
        for value in row:
            a, b = abs(value).as_integer_ratio()
            c, d = scale.as_integer_ratio()
            whole, part = divmod(a * d, b * c)
            up = part * 2 > b * c or (part * 2 == b * c and whole % 2 == 1)
            code = min(127, whole + int(up))
            quantized.append(code if value > 0 else -code)
        rows.append(quantized)
        scales.append(scale)
    digest = hashlib.sha256(b"".join(struct.pack("<1152b", *r) for r in rows))
    check(digest.hexdigest() == cert["w8_sha256"], "W8")
    return rows, scales, biases


def determinant(mat):
    """Fraction-free elimination with exact divisions over the integers."""
    last = sign = 1
    n = len(mat)
    for k in range(n - 1):
        pivot = next((i for i in range(k, n) if mat[i][k]), None)
        if pivot is None:
            return 0
        if pivot != k:
            mat[k], mat[pivot] = mat[pivot], mat[k]
            sign *= -1
        top = mat[k]
        for row in mat[k + 1:]:
            for j in range(k + 1, n):
                row[j], rem = divmod(row[j] * top[k] - row[k] * top[j], last)
                check(rem == 0, "non-integral elimination")
        last = top[k]
    return sign * mat[-1][-1]


def reachable_span(coefficients):
    """Translate negative digits, grow small exact sets, then join intervals."""
    magnitudes = sorted(abs(x) for x in coefficients if x)
    choices = {0}
    span = 0
    for index, w in enumerate(magnitudes):
        if span + 1 >= magnitudes[-1]:
            # All remaining translates overlap or touch the current run.
            return span + 7 * sum(magnitudes[index:])
        choices = {x + w * k for x in choices for k in range(8)}
        runs = itertools.groupby(
            enumerate(sorted(choices)), key=lambda pair: pair[1] - pair[0]
        )
        span = max(sum(1 for _ in run) - 1 for _, run in runs)
    return span


def check_readout(rows, scales, biases):
    det_bits = []
    for tap in (0, 2, 6, 8):
        d = determinant([[row[9*c + tap] for c in range(128)] for row in rows])
        check(d != 0 and d % 65537 != 0, "corner", tap)
        det_bits.append(abs(d).bit_length())

    margins = []
    for row, scale, bias in zip(rows, scales, biases, strict=True):
        bound = 7 * sum(abs(x) for x in row)
        for tap in range(9):
            span = reachable_span(row[9 + tap::9])
            for i in range(4):
                unit = Q(scale) * Q(2)**(i-5)
                peak = abs(Q(bias)) + bound * unit
                upper = Q(2)**math.frexp(float(peak))[1]
                check(peak <= upper < 2**127 and upper >= Q(2)**-126, peak)
                # Full spacing at a power of two covering the pre-rounding
                # peak bounds both the rounded data and its rounding cell.
                width = upper * (Q(1, 128) + Q(1, 1 << 23))
                check(unit * span > width, tap, i)
                margins.append(span - math.floor(width / unit))
    return dict(corner_determinant_bits=det_bits, checked=len(margins),
                least_independent_margin=min(margins))


def source_interval(x):
    """Enclose exp(-x) by rational powers, then cover BF16 rounding."""
    # Verify an exact binary32 representation with zero low significand bits.
    bits = int.from_bytes(struct.pack("<f", float(x)), "little")
    check(bits % 65536 == 0 and Q(nearest32(float(x))) == x and -1 <= x <= 4, x)
    n = 1024
    low, high = (1 - x/n)**n, (1 + x/n)**(-n)
    left, right = sorted((x / (1 + low), x / (1 + high)))
    pad = max(abs(left), abs(right)) / 256 + Q(1, 2**134)
    return left - pad, right + pad


def check_probes(cert):
    seen = set()
    for word, _, label in cert["activation"]["early"]:
        a, b = source_interval(Q(word))
        check(max(abs(a), abs(b)) <= Q(7, 32), word)
        for i in range(4):
            check(round(a * (32 >> i)) == round(b * (32 >> i)) == label[i], word, i)
        seen.add(tuple(label))
    check(len(seen) == 25, "distinct early words")
    for i, words in enumerate(cert["activation"]["later"]):
        check(len(words) == 8, i)
        for digit, word in enumerate(words):
            a, b = source_interval(Q(word))
            check(round(a * (32 >> i)) == round(b * (32 >> i)) == digit, i, digit)
            check(max(abs(a), abs(b)) * (32 >> i) <= 7, word)
            if digit == 7:
                check(a * (32 >> i) > Q(7, 2), "anchor", word)
    return dict(early=len(seen), later=32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cert = json.loads(args.certificate.read_text())
    rows, scales, biases = verify_weights(cert, args.weights)
    result = dict(outputs=check_readout(rows, scales, biases), probes=check_probes(cert))
    check(cert["conditions_met"] and cert["rounding"]["cases"] == 4608, "primal result")
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result)


if __name__ == "__main__":
    main()
