"""Integer reference for a declared FP32/E4 source-applicability contract.

This is not a GPU converter, RNG implementation or device-cost measurement.
"""

from bisect import bisect_left
from functools import lru_cache
from hashlib import sha256
import struct


RECORD = struct.Struct("<IHB")
GROUP = struct.Struct("<IIHBI32s")
MATCHINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
F2 = (((0, 1), (2, -1)), ((1, 1), (2, 1)),
      ((1, -1), (2, 1)), ((1, 1), (3, -1)))


@lru_cache(maxsize=8192)
def ratio(word):
    exponent = (word >> 23) & 255
    if exponent == 255:
        raise ValueError("nonfinite binary32")
    significand = word & 0x7FFFFF
    power = -149
    if exponent:
        significand |= 1 << 23
        power = exponent - 150
    if word >> 31:
        significand = -significand
    return ((significand << power, 1) if power >= 0
            else (significand, 1 << -power))


def floor_log2(numerator, denominator):
    exponent = numerator.bit_length() - denominator.bit_length()
    if (numerator < denominator << exponent if exponent >= 0
            else numerator << -exponent < denominator):
        exponent -= 1
    return exponent


def rounded(numerator, denominator, *, upward=False):
    if denominator <= 0:
        raise ValueError("positive denominator required")
    sign = 0x80000000 if numerator < 0 else 0
    numerator = abs(numerator)
    if numerator == 0:
        return sign
    exponent = floor_log2(numerator, denominator)
    shift = 149 if exponent < -126 else 23 - exponent
    if shift >= 0:
        numerator <<= shift
    else:
        denominator <<= -shift
    quotient, remainder = divmod(numerator, denominator)
    if remainder and (upward or 2 * remainder > denominator
                      or 2 * remainder == denominator and quotient & 1):
        quotient += 1
    if exponent < -126:
        return sign | quotient
    if quotient == 1 << 24:
        quotient >>= 1
        exponent += 1
    if exponent > 127:
        return sign | 0x7F800000
    return sign | ((exponent + 127) << 23) | (quotient - (1 << 23))


def add(left, right):
    a, b = ratio(left), ratio(right)
    numerator = a[0] * b[1] + b[0] * a[1]
    if numerator == 0:
        return 0x80000000 if left == right == 0x80000000 else 0
    return rounded(numerator, a[1] * b[1])


def signed(word, coefficient):
    return word ^ (0x80000000 if coefficient < 0 else 0)


E4_UNITS = tuple(m if e == 0 else (8 + m) << (e - 1)
                 for code in range(127) for e, m in [(code >> 3, code & 7)])
E4_WORDS = tuple(rounded(value, 512) for value in E4_UNITS)


def scale(maximum, kind):
    if maximum == 0:
        return 0x3F800000
    n, d = ratio(maximum)
    if kind == "linear":
        return rounded(n, d * 448, upward=True)
    if kind != "pot":
        raise ValueError("unknown scale control")
    e = floor_log2(n, d * 448)
    covered = n <= d * 448 * (1 << e) if e >= 0 else n << -e <= d * 448
    e += not covered
    return rounded(1 << e, 1) if e >= 0 else rounded(1, 1 << -e)


def normalize(word, scale_word):
    if word & 0x7FFFFFFF == 0:
        return word
    a, b = ratio(word), ratio(scale_word)
    if b[0] <= 0:
        raise ValueError("nonpositive scale")
    value = rounded(a[0] * b[1], a[1] * b[0])
    if value & 0x7FFFFFFF > E4_WORDS[-1]:
        raise ValueError("normalized source outside E4 finite range")
    return value


def probability(word, source_word):
    absolute = word & 0x7FFFFFFF
    upper = bisect_left(E4_WORDS, absolute)
    base_flags = 64 if source_word & 65535 == 0 else 0
    if upper == len(E4_WORDS):
        raise ValueError("E4 range exceeded")
    if E4_WORDS[upper] == absolute:
        return 0, base_flags | 32, 0, True
    lower = upper - 1
    n, d = ratio(absolute)
    gap = E4_UNITS[upper] - E4_UNITS[lower]
    count, remainder = divmod((n * 512 - E4_UNITS[lower] * d) * 65536, d * gap)
    width = 16 - ((count & -count).bit_length() - 1) if count else 0
    flags = base_flags | width | (32 if remainder == 0 else 0)
    bias = rounded(remainder, 512 * d * 65536)
    bn, bd = ratio(bias)
    if bn * (512 * d * 65536) != remainder * bd:
        raise ValueError("bias remainder is not exactly representable")
    return count, flags, bias, False


def matching(flags):
    mask = 0
    widths = [flag & 31 for flag in flags]
    for index, pairs in enumerate(MATCHINGS):
        if all(widths[i] + widths[j] <= 16 for i, j in pairs):
            mask |= 1 << index
    first = (mask & -mask).bit_length() - 1 if mask else 3
    return mask | first << 3


def cohorts(arrays):
    """Rows are explicit channel vectors; F2 applies the y axis before x."""
    patches = arrays["sana-conv-first-wide"]

    def at(row, channel, y, x):
        return patches[((row * 1024 + channel) * 6 + y) * 6 + x]

    raw = ([at(row, c, y, x) for c in range(1024)]
           for row in range(4) for y in range(6) for x in range(6))
    yield "sana_raw", raw, 144, 1024

    def f2_rows():
        for yr in F2:
            for xr in F2:
                for oy, ox in ((0, 0), (0, 2), (2, 0), (2, 2)):
                    for row in range(4):
                        result = []
                        for c in range(1024):
                            terms = []
                            for x, xs in xr:
                                terms.append(signed(add(
                                    signed(at(row, c, oy + yr[0][0], ox + x), yr[0][1]),
                                    signed(at(row, c, oy + yr[1][0], ox + x), yr[1][1])), xs))
                            result.append(add(*terms))
                        yield result
    yield "sana_f2", f2_rows(), 256, 1024
    for name, key, width in (("ltx_attention", "ltx-first-attention-output", 4096),
                             ("ltx_ffn", "ltx-first-ffn-last", 16384)):
        source = arrays[key]
        yield name, (source[i:i + width] for i in range(0, len(source), width)), 4, width


def source_digest(words):
    return sha256(struct.pack(f"<{len(words)}I", *words)).digest()
