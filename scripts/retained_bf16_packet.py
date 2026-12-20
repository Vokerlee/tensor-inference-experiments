"""Reversible storage for 256 finite BF16 words, with an optional E4M3 prefix."""

from bisect import bisect_left
from collections import Counter
import struct
from functools import cache

from conv_lattice_promotion import raw_integer
from dyadic_activation_codebook import E4M3FN


LANES = 256
RAW_BYTES = LANES * 2
BITMAP_BYTES = LANES // 8
WORDS = struct.Struct("<256H")
RAW, EXPONENT, EXCEPTIONS, PREFIX = range(4)
PREFIX_BYTES = 3 + LANES


def pack(values, width):
    bits = 0
    for value in reversed(values):
        bits = (bits << width) | value
    return bits.to_bytes((len(values) * width + 7) // 8, "little")


def unpack(payload, count, width):
    bits = int.from_bytes(payload, "little")
    mask = (1 << width) - 1
    return [(bits >> (index * width)) & mask for index in range(count)]


def nearest(levels, value):
    high = min(len(levels) - 1, bisect_left(levels, value))
    low = max(0, high - 1)
    return min((low, high), key=lambda index: (abs(levels[index] - value), index % 2))


def e4m3_prefix(words):
    magnitudes = tuple(abs(raw_integer(word)) for word in words)
    shift = E4M3FN.cover(max(magnitudes))
    levels = tuple(value << max(shift, 0) for value in E4M3FN.codes)
    codes = bytes(nearest(levels, magnitude << max(-shift, 0)) | ((word >> 8) & 128)
                  for word, magnitude in zip(words, magnitudes, strict=True))
    return struct.pack("<Bh", PREFIX, shift) + codes


@cache
def predictors(shift):
    source_scale = max(-shift, 0)
    grid = tuple(raw_integer(word) << source_scale for word in range(0x7f80))
    return tuple(nearest(grid, value << max(shift, 0)) for value in E4M3FN.codes)


def prefix_predictions(prefix, lanes=LANES):
    _, shift = struct.unpack_from("<Bh", prefix)
    grid = predictors(shift)
    return [grid[code & 127] | ((code & 128) << 8) for code in prefix[3:3 + lanes]]


def raw_record(words):
    return bytes([RAW]) + struct.pack(f"<{len(words)}H", *words)


def patch_layout(values, base, width):
    limit = 1 << width
    inliers = []
    escapes = []
    mask = 0
    for index, value in enumerate(values):
        delta = value - base
        if 0 <= delta < limit:
            inliers.append(delta)
        else:
            mask |= 1 << index
            escapes.append(index)
    return inliers, escapes, mask


def exception_tail(words, indices):
    return struct.pack(f"<{len(indices)}H", *(words[index] for index in indices))


def encode_prefix(words):
    prefix = e4m3_prefix(words)
    lanes = len(words)
    bitmap_bytes = (lanes + 7) // 8
    predicted = prefix_predictions(prefix, lanes)
    # Predictor uses the same sign as the original, including signed zeros.
    residuals = [int(word & 32767) - int(guess & 32767)
                 for word, guess in zip(words, predicted, strict=True)]
    best = raw_record(words)
    for width in range(15):
        deltas, escapes, mask = patch_layout(residuals, -((1 << width) // 2), width)
        mask_bytes = bitmap_bytes if escapes else 0
        size = len(prefix) + 1 + mask_bytes + (len(deltas) * width + 7) // 8 + 2 * len(escapes)
        if size < len(best):
            best = (prefix + bytes([width | (128 if escapes else 0)])
                    + mask.to_bytes(mask_bytes, "little") + pack(deltas, width)
                    + exception_tail(words, escapes))
    return best


def encode_exponent(words):
    lanes = len(words)
    bitmap_bytes = (lanes + 7) // 8
    exponents = [(word >> 7) & 255 for word in words]
    counts = sorted(Counter(exponents).items())
    best = raw_record(words)
    for width in range(8):
        limit = 1 << width
        for base, _ in counts:
            n = sum(count for exponent, count in counts if base <= exponent < base + limit)
            size = 3 + n + (n * width + 7) // 8 + (bitmap_bytes if n < lanes else 0) + 2 * (lanes - n)
            if size >= len(best):
                continue
            deltas, escapes, mask = patch_layout(exponents, base, width)
            fractions = bytes((word & 127) | ((word >> 8) & 128)
                              for index, word in enumerate(words) if not ((mask >> index) & 1))
            tag = EXCEPTIONS if escapes else EXPONENT
            best = (bytes([tag, width, base]) + mask.to_bytes(bitmap_bytes if escapes else 0, "little")
                    + fractions + pack(deltas, width) + exception_tail(words, escapes))
    return best


def decode(record, *, lanes=LANES):
    tag = record[0]
    prefix_bytes = 3 + lanes
    bitmap_bytes = (lanes + 7) // 8
    if tag == RAW:
        return struct.unpack(f"<{lanes}H", record[1:])
    if tag == PREFIX:
        header = prefix_bytes + 1
        flags = record[prefix_bytes]
        width = flags & 127
        bitmap = bool(flags & 128)
        base = -((1 << width) // 2)
        predictor = prefix_predictions(record, lanes)
    elif tag in (EXPONENT, EXCEPTIONS):
        header = 3
        width, base = record[1:header]
        bitmap = tag == EXCEPTIONS
    else:
        raise ValueError(f"Unknown packet tag {tag}")
    offset = header + (bitmap_bytes if bitmap else 0)
    mask = int.from_bytes(record[header:offset], "little")
    n = lanes - mask.bit_count()
    if tag != PREFIX:
        fractions = iter(record[offset:offset + n])
        offset += n
    end = offset + (n * width + 7) // 8
    deltas = iter(unpack(record[offset:end], n, width))
    escaped = iter(struct.unpack(f"<{lanes - n}H", record[end:]))
    words = []
    for index in range(lanes):
        if (mask >> index) & 1:
            word = next(escaped)
        else:
            value = base + next(deltas)
            if tag == PREFIX:
                word = predictor[index] + value
            else:
                fraction = next(fractions)
                word = ((fraction & 128) << 8) | (value << 7) | (fraction & 127)
        words.append(word)
    return tuple(words)
