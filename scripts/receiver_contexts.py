"""A restricted RTO cache and receiving-action reference, not a native backend.

Sources are finite BF16 values in [-1, 1]. T=1/16 and the maximum POT gain
is one. Only the stated BF16/FP32 receiving sequence is supported. This does
not preserve arbitrary output words, nearest codes, branches or network quality.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
import struct

from finite_native_cache import book, value as target_value, words
from floating_observations import power


T = power(-4)
PRECISIONS = (8, 24)
FORMATS = ('e4m3fn', 'e5m2')
SCALES = range(-127, 128)


class Refused(ValueError):
    """The request does not meet the frozen receiving/cache contract."""


def native_value(word, precision):
    if precision not in PRECISIONS or type(word) is not int or not 0 <= word < 1 << (precision + 8):
        raise Refused('a declared native word is required')
    fraction = word & ((1 << (precision - 1)) - 1)
    exponent = (word >> (precision - 1)) & 255
    if exponent == 255:
        raise Refused('nonfinite native words are excluded')
    mantissa = fraction + ((1 << (precision - 1)) if exponent else 0)
    result = mantissa * power((exponent - 127 if exponent else -126) - precision + 1)
    return -result if word >> (precision + 7) else result


def round_word(number, precision):
    if precision not in PRECISIONS:
        raise Refused('only BF16 and FP32 receivers are admitted')
    number = F(number)
    if not number:
        return 0
    magnitude = abs(number)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    exponent -= magnitude < power(exponent)
    quantum = power(max(exponent - precision + 1, -125 - precision))
    ratio = magnitude / quantum
    integer, remainder = divmod(ratio.numerator, ratio.denominator)
    integer += 2 * remainder > ratio.denominator or (2 * remainder == ratio.denominator and integer & 1)
    rounded = integer * quantum
    if not rounded:
        return 0
    exponent = rounded.numerator.bit_length() - rounded.denominator.bit_length()
    exponent -= rounded < power(exponent)
    if exponent > 127:
        raise Refused('native overflow leaves this experiment')
    if exponent < -126:
        body = int(rounded / power(-125 - precision))
    else:
        significand = int(rounded / power(exponent - precision + 1))
        body = ((exponent + 127) << (precision - 1)) | (significand - (1 << (precision - 1)))
    return body | (int(number < 0) << (precision + 7))


MAX32 = native_value(0x7F7FFFFF, 24)


def round_odd(number, quantum):
    ratio = F(number) / quantum
    lower, remainder = divmod(ratio.numerator, ratio.denominator)
    if not remainder:
        return F(number)
    return (lower if lower & 1 else lower + 1) * quantum


def nearest_grid(number, quantum):
    ratio = F(number) / quantum
    lower, remainder = divmod(ratio.numerator, ratio.denominator)
    lower += 2 * remainder > ratio.denominator or (2 * remainder == ratio.denominator and lower & 1)
    return lower * quantum


def represented(word, precision):
    if precision not in PRECISIONS:
        raise Refused('unsupported cache precision')
    value = native_value(word, 8)
    if abs(value) > 1:
        raise Refused('the source range is [-1, 1]')
    result = round_odd(value, power(-5 - precision))
    encoded = round_word(result, 8)
    if native_value(encoded, 8) != result:
        raise Refused('the representative is not exact BF16')
    return encoded


def label(word, precision):
    representative = represented(word, precision)
    value = native_value(representative, 8)
    boundary = power(3 - precision)
    if abs(value) < boundary:
        return int(value / power(-5 - precision)) + 255
    first = round_word(boundary, 8)
    outer = 0x3F80 - first + 1
    return 511 + int(value < 0) * outer + (representative & 0x7FFF) - first


def decode_label(index, precision):
    if precision not in PRECISIONS or type(index) is not int:
        raise Refused('a supported integer label is required')
    first = round_word(power(3 - precision), 8)
    outer = 0x3F80 - first + 1
    if not 0 <= index < 511 + 2 * outer:
        raise Refused('label outside the bounded source alphabet')
    if index <= 510:
        return round_word((index - 255) * power(-5 - precision), 8)
    sign, offset = divmod(index - 511, outer)
    return (first + offset) | (sign << 15)


@dataclass(frozen=True)
class Cache:
    source_id: str
    epoch: int
    frame: bytes


def prepare(source_words, precision, *, source_id, epoch=0):
    if not source_id or type(epoch) is not int or epoch < 0 or precision not in PRECISIONS:
        raise Refused('source binding and receiving precision are required')
    source_words = tuple(source_words)
    if not 1 <= len(source_words) <= 65535:
        raise Refused('source length must fit the frame')
    width = 11 if precision == 8 else 13
    packed = sum(label(word, precision) << (width * i) for i, word in enumerate(source_words))
    header = struct.pack('<BBBBbbH', 1, 0, precision, width, -4, 0, len(source_words))
    payload = packed.to_bytes((len(source_words) * width + 7) // 8, 'little')
    return Cache(source_id, epoch, header + payload)


def read(cache, precision, *, source_id, epoch):
    if not isinstance(cache, Cache) or (cache.source_id, cache.epoch) != (source_id, epoch):
        raise Refused('source identity/epoch mismatch')
    if len(cache.frame) < 8 or precision not in PRECISIONS:
        raise Refused('truncated or unsupported cache')
    version, source, actual, width, tolerance, gain, length = struct.unpack('<BBBBbbH', cache.frame[:8])
    expected = 11 if precision == 8 else 13
    if (version, source, actual, width, tolerance, gain) != (1, 0, precision, expected, -4, 0) or not length:
        raise Refused('cache contract mismatch')
    if len(cache.frame) != 8 + (length * width + 7) // 8:
        raise Refused('frame size mismatch')
    payload = int.from_bytes(cache.frame[8:], 'little')
    if payload >> (length * width):
        raise Refused('nonzero unused payload bits')
    return tuple(decode_label((payload >> (i * width)) & ((1 << width) - 1), precision)
                 for i in range(length))


def trace(source_words, precision, gain, biases, *, wide_bias=False):
    """Laboratory arithmetic; this function does not validate the safe gain menu."""
    if len(source_words) != len(biases):
        raise Refused('source/bias shape mismatch')
    products, outputs = [], []
    for source, bias in zip(source_words, biases):
        product = round_word(native_value(source, 8) * gain, precision)
        exact = native_value(product, precision) + native_value(bias, 24 if wide_bias else precision)
        if wide_bias:
            exact = native_value(round_word(exact, 24), 24)
        products.append(product)
        outputs.append(round_word(exact, precision))
    return dict(products=products, outputs=outputs)


def evaluate(cache, precision, gain, biases, *, source_id, epoch):
    source_words = read(cache, precision, source_id=source_id, epoch=epoch)
    gain = F(gain)
    if (not 0 < gain <= 1 or gain.numerator != 1
            or gain.denominator & (gain.denominator - 1)
            or gain < power(-126) or native_value(round_word(gain, precision), precision) != gain):
        raise Refused('the gain must be a normal power of two no larger than one')
    return trace(source_words, precision, gain, biases)


def observations(outputs, precision):
    return [None if abs(native_value(word, precision)) <= T else word for word in outputs]


@lru_cache(maxsize=255)
def scale_value(scale):
    return power(scale)


def nearest_target(number, name, scale):
    values = book(name)
    factor = scale_value(scale)
    limit = MAX32 / factor
    first, stop = bisect_left(values, -limit), bisect_right(values, limit)
    index = bisect_left(values, number / factor, first, stop)
    choices = (j for j in (index - 1, index) if first <= j < stop)
    selected = min(choices, key=lambda j: (abs(number - values[j] * factor), words(name)[values[j]] & 1,
                                         words(name)[values[j]]))
    return words(name)[values[selected]], values[selected] * factor


def common_actions(outputs, precision, *, force_stars=False):
    values = [native_value(word, precision) for word in outputs]
    if force_stars:
        values = [F(0) if abs(value) <= T else value for value in values]
    active = sorted(set(values))
    results = {}
    for name in FORMATS:
        mask, selected = 0, None
        for scale in SCALES:
            decoded = {value: nearest_target(value, name, scale) for value in active}
            if all(abs(value - decoded[value][1]) <= T for value in active):
                mask |= 1 << (scale + 127)
                if selected is None:
                    selected = dict(scale=scale, codes=[decoded[value][0] for value in values])
        results[name] = dict(mask=f'{mask:064x}', selected=selected)
    return results


def emitted_value(code, name, scale):
    value = target_value(code, name) * scale_value(scale)
    if abs(value) > MAX32:
        raise Refused('undefined finite FP32 target decoding')
    return value
