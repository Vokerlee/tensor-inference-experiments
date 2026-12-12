"""A declared 4x4 Winograd consumer for an existing query-only source codec.

This constructed contract checks representation compatibility, not convolution
quality, frequency on neural activations, hardware time or energy.
"""

import numpy as np

from bf16_query_window import as_float32, encode


K_VALUES = tuple(range(8, 27))
LAST_VALUES = {"below": 0.5 - 2**-9, "boundary": 0.5, "above": 0.5 + 2**-8}


def canonical(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("finite binary32 values required")
    return np.where(values == 0, np.float32(0), values).astype(np.float32)


def rounded(values, precision):
    values = canonical(values)
    if precision == "fp32":
        return values
    if precision != "bf16":
        raise ValueError("fp32 or bf16 operation rounding required")
    words = values.view(np.uint32)
    words = (words + np.uint32(0x7FFF) + ((words >> 16) & 1)) & np.uint32(0xFFFF0000)
    return canonical(words.view(np.float32))


def transform(tile, precision):
    tile = canonical(tile)
    if tile.shape != (4, 4):
        raise ValueError("one complete 4x4 input tile required")

    def axis(values):
        return np.stack([
            rounded(values[0] - values[2], precision),
            rounded(values[1] + values[2], precision),
            rounded(values[2] - values[1], precision),
            rounded(values[1] - values[3], precision),
        ])

    return canonical(axis(axis(tile).T).T)


def quantize(values):
    values = canonical(values)
    maximum = np.max(np.abs(values))
    scale = np.float32(maximum / np.float32(127))
    ratios = np.zeros_like(values)
    if scale != 0:
        np.divide(values, scale, out=ratios)
    return {
        "words": values.view(np.uint32).ravel().tolist(),
        "scale_word": int(np.asarray(scale).view(np.uint32)),
        "ratio_words": canonical(ratios).view(np.uint32).ravel().tolist(),
        "codes": np.clip(np.rint(ratios), -127, 127).astype(np.int16).ravel().tolist(),
    }


def case(k, last, sign):
    if k not in K_VALUES or last not in LAST_VALUES or sign not in (-1, 1):
        raise ValueError("case is outside the prespecified finite family")
    tile = np.zeros((4, 4), dtype=np.float32)
    tile[:, 0] = [1, 0, sign * 2.0**-k, LAST_VALUES[last]]
    words32 = tile.ravel().view(np.uint32)
    if np.any(words32 & 0xFFFF):
        raise ValueError("the source must be exactly BF16 representable")
    source = (words32 >> 16).astype(np.uint16).reshape(1, 16)
    packed = encode(source)
    decoded_words = packed.decode_words()
    decoded = as_float32(decoded_words).reshape(4, 4)
    outputs = {
        view + "_" + precision: quantize(transform(values, precision))
        for view, values in [("raw", tile), ("base", decoded)]
        for precision in ("fp32", "bf16")
    }
    source_query = quantize(tile)
    decoded_query = quantize(decoded)
    if source_query["codes"] != decoded_query["codes"]:
        raise AssertionError("the admitted containing scalar query changed")
    return {
        "k": k, "last": last, "sign": sign,
        "source_words": source.ravel().tolist(),
        "payload_hex": packed.payload.tobytes().hex(),
        "maximum_word": int(packed.maximum_words[0]),
        "decoded_words": decoded_words.ravel().tolist(),
        "source_query": source_query, "decoded_query": decoded_query,
        "outputs": outputs,
    }
