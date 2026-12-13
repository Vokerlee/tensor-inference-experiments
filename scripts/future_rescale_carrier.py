"""Finite query-preserving byte states for late dyadic attenuation.

Codes are retained-state ordinals, not native FP8 arithmetic operands. The
declared final quantizer clips positive scaled E4M3 values at one.
"""

from bisect import bisect_left
from fractions import Fraction as F
import math

from compiled_observer import ceil_positive, scalar
from directed_packing import bf16_word, from_bf16, from_word32, word32
from prepared_probability import e4m3_book

BOOK = e4m3_book()
MIDPOINTS = [float(x) for x in BOOK.midpoints]
BETA = F(1, 2**18)


def state_count(ceiling):
    if ceiling not in (1, 2):
        raise ValueError('Declared source ceiling must be one or two')
    return 240 if ceiling == 1 else 256


def upper_owns(integer):
    low_bit = integer & -integer
    return bool(integer & (low_bit << 1))


def encode_word(source, ceiling=2):
    count = state_count(ceiling)
    if source == 0x80000000:
        source = 0
    maximum = 0x3f800000 if ceiling == 1 else 0x40000000
    if type(source) is not int or not 0 <= source <= maximum:
        raise ValueError('Finite nonnegative in-domain FP32 word required')
    exponent = ((source >> 23) & 255) - 127
    if exponent < -18:
        return 0
    fraction = source & 0x7fffff
    if exponent < -14:
        mantissa = 2**23 + fraction
        shift = 23 - (exponent + 18)
        ordinal = mantissa >> shift
        exact = mantissa & (2**shift - 1) == 0
        tie_integer = ordinal
    else:
        ordinal = 16 * (exponent + 15) + (fraction >> 19)
        exact = fraction & (2**19 - 1) == 0
        tie_integer = 16 + (fraction >> 19)
    if ordinal >= count:
        return count - 1
    return ordinal - (exact and ordinal > 0 and not upper_owns(tie_integer))


def representative(code, ceiling=2):
    if type(code) is not int or not 0 <= code < state_count(ceiling):
        raise ValueError('Used byte state required')
    if code < 16:
        return bf16_word((2 * code + 1) * 2.0**-19)
    exponent, fraction = code // 16 - 15, code % 16
    return ((exponent + 127) << 7) | (4 + 8 * fraction)


def quantize_word(source):
    x = from_word32(source)
    if not math.isfinite(x) or x < 0:
        raise ValueError('Finite nonnegative quantizer source required')
    i = bisect_left(MIDPOINTS, x)
    if i < len(MIDPOINTS) and x == MIDPOINTS[i] and (i + 1) % 2 == 0:
        i += 1
    return i


def rescale_word(source, exponent):
    if type(exponent) is not int or exponent < 0:
        raise ValueError('Nonnegative integral attenuation required')
    if not 0 <= source <= 0x40000000:
        raise ValueError('Nonnegative FP32 source at most two required')
    return 0 if exponent > 200 else word32(math.ldexp(from_word32(source), -exponent))


def update(code, exponent, ceiling=2):
    if type(exponent) is not int or exponent < 0:
        raise ValueError('Nonnegative integral attenuation required')
    state_count(ceiling)
    decoded = representative(code, ceiling)
    return encode_word(rescale_word(decoded << 16, exponent), ceiling)


def final_code(code, exponent, ceiling=2):
    return quantize_word(rescale_word(representative(code, ceiling) << 16, exponent))


def encode_twelve(source, ceiling=2):
    state_count(ceiling)
    maximum = 0x3f80 if ceiling == 1 else 0x4000
    if source == 0x8000:
        source = 0
    if type(source) is not int or not 0 <= source <= maximum:
        raise ValueError('In-domain BF16 source required')
    return max(0, source - 0x3680)


def decode_twelve(code, ceiling=2):
    maximum = (0x3f80 if ceiling == 1 else 0x4000) - 0x3680
    state_count(ceiling)
    if type(code) is not int or not 0 <= code <= maximum:
        raise ValueError('Used twelve-bit state required')
    return code + 0x3680 if code else 0


def nearest_positive(x):
    high = ceil_positive(x)
    if scalar(high) == x or high == 0:
        return high
    low = high - 1
    a, b = x - scalar(low), scalar(high) - x
    return low if a < b or a == b and low % 2 == 0 else high


def distinguishing_factor(low, high):
    if not 0x3680 <= low < high <= 0x4000:
        raise ValueError('Ordered retained BF16 classes required')
    if low == 0x3680:
        return word32(1.0)
    return nearest_positive(2 * BETA / (F(from_bf16(low)) + F(from_bf16(high))))


def multiply_words(source, factor):
    if not 0 <= source <= 0x40000000 or not 0 <= factor <= 0x3f800000:
        raise ValueError('Declared source/factor domain required')
    return word32(from_word32(source) * from_word32(factor))


def round_odd_word(source):
    x = F(from_word32(source))
    if not 0 <= x <= 2:
        raise ValueError('Declared nonnegative source required')
    if x == 0:
        return 0
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    exponent -= x < F(2) ** exponent
    step = F(2) ** max(-19, exponent - 5)
    integer = x // step
    if integer * step != x and integer % 2 == 0:
        integer += 1
    return bf16_word(float(integer * step))


def pack_twelve(codes):
    result, buffer, bits = bytearray(), 0, 0
    for code in codes:
        if type(code) is not int or not 0 <= code < 4096:
            raise ValueError('Unsigned twelve-bit code required')
        buffer |= code << bits
        bits += 12
        while bits >= 8:
            result.append(buffer & 255)
            buffer >>= 8
            bits -= 8
    if bits:
        result.append(buffer)
    return bytes(result)
