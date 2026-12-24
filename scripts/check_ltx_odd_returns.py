"""Decide whether a static compiler must protect any central high-digit dot."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import struct

from ltx_return_weights import load_layer


LIMIT = 1 << 24
TAPS = tuple(product(range(3), repeat=3))
PLANES = tuple(product((1, -1), repeat=3))
SIGNS = tuple(tuple(a**i * b**j * c**k for i, j, k in TAPS) for a, b, c in PLANES)
BUCKETS = tuple(4 * (i % 2) + 2 * (j % 2) + k % 2 for i, j, k in TAPS)


def units(bits):
    # BF16 as an exact integer times 2**-133.
    exp = (bits >> 7) & 255
    if exp == 255:
        raise ValueError("nonfinite weight")
    x = ((128 + bits % 128) << (exp - 1)) if exp else bits % 128
    return -x if bits >> 15 else x


def encode(value, peak):
    if peak == 0:
        return 0
    q, remainder = divmod(127 * abs(value), peak)
    q += 2 * remainder > peak or (2 * remainder == peak and q % 2)
    return -q if value < 0 else q


def transform(taps):
    parity = [0] * 8
    for b, v in zip(BUCKETS, taps, strict=True):
        parity[b] += v
    for bit in (1, 2, 4):
        for i in range(8):
            if not (i & bit):
                a, b = parity[i], parity[i + bit]
                parity[i], parity[i + bit] = a + b, a - b
    return parity


def certificate(column):
    norm = sum(map(abs, column))
    smallest = min((abs(w) for w in column if w & 1), default=None)
    bound = 32 * norm
    largest_odd = bound - smallest if smallest is not None else None
    unsafe = largest_odd is not None and largest_odd > LIMIT
    if unsafe:
        digits = [32 if w >= 0 else -32 for w in column]
        j = next(i for i, w in enumerate(column) if abs(w) == smallest)
        digits[j] += -1 if column[j] > 0 else 1
        exact = sum(w * h for w, h in zip(column, digits, strict=True))
        assert exact == largest_odd and struct.unpack("<f", struct.pack("<f", exact))[0] != exact
    return norm, largest_odd, unsafe


def audit(words):
    groups = []
    digest = hashlib.sha256()
    checked = 0
    for group in range(8):
        summaries = [dict(plane=t, largest_norm=0, largest_odd=0, norm_flags=0,
                          vulnerable=[], peak_abs_weight=0) for t in range(8)]
        for output in range(128 * group, 128 * (group + 1)):
            bits = struct.unpack_from("<6912H", words, output * 13824)
            values = list(map(units, bits))
            peak = max(map(abs, values))
            codes = [encode(v, peak) for v in values]
            assert max(map(abs, codes)) == (127 if peak else 0)
            digest.update(struct.pack("<6912b", *codes))
            vectors = []
            for i in range(0, 6912, 27):
                taps = codes[i:i+27]
                vector = transform(taps)
                if output % 128 == 0:
                    direct = [sum(w * s for w, s in zip(taps, signs, strict=True))
                              for signs in SIGNS]
                    assert direct == vector
                    checked += 1
                vectors.append(vector)
            for summary, col in zip(summaries, zip(*vectors), strict=True):
                norm, odd, unsafe = certificate(col)
                summary["largest_norm"] = max(summary["largest_norm"], norm)
                summary["largest_odd"] = max(summary["largest_odd"], odd or 0)
                summary["peak_abs_weight"] = max(summary["peak_abs_weight"], max(map(abs, col)))
                summary["norm_flags"] += int(32 * norm > LIMIT)
                if unsafe:
                    summary["vulnerable"].append(output)
        groups.append(summaries)
    flat = [row for group in groups for row in group]
    return dict(vulnerable_planes=sum(bool(p["vulnerable"]) for p in flat),
                vulnerable_columns=sum(len(p["vulnerable"]) for p in flat),
                norm_flags=sum(p["norm_flags"] for p in flat),
                maximum_digit_bound=32 * max(p["largest_norm"] for p in flat),
                maximum_odd=max(p["largest_odd"] for p in flat),
                maximum_coefficient=max(p["peak_abs_weight"] for p in flat),
                direct_filter_checks=checked, int8_sha256=digest.hexdigest(), groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="existing local file instead of bounded HTTP ranges")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Full-range adverse column and a false alarm of the norm-only test.
    assert certificate([3429] * 255 + [3428])[2]
    assert certificate([3000] * 256) == (768000, None, False)
    assert [encode(i, 254) for i in (1, 3, -1, -3)] == [0, 2, 0, -2]
    identity, words = load_layer(args.checkpoint)
    result = dict(source=identity, audit=audit(words))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
