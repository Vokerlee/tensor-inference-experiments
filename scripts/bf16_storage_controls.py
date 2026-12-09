"""Price simple lossless BF16 cell controls, with explicit headers and escapes.

These are analytical formats, not reproductions of ZipServ or DFloat11 kernels.
Each cell has a two-byte format header. A raw escape keeps all sixteen bits;
span coding retains sign/mantissa and exponent deltas; dictionary coding also
pays one exponent byte per dictionary entry. Widths/counts fit the header for
the supported cell sizes. Kernel operations and metadata access are not timed.
"""

import numpy as np

from bf16_query_window import finite_words


WIDTHS = np.array([value.bit_length() for value in range(257)], dtype=np.int16)


def cell_costs(words):
    finite_words(words)
    size = words.shape[-1]
    if size > 256:
        raise ValueError("storage control cells are limited to 256 values")
    exponent = ((words >> 7) & 255).astype(np.int16)
    low, high = exponent.min(axis=-1), exponent.max(axis=-1)
    span_width = WIDTHS[high - low]
    sorted_exponents = np.sort(exponent, axis=-1)
    unique = 1 + np.count_nonzero(np.diff(sorted_exponents, axis=-1), axis=-1)
    dictionary_width = WIDTHS[unique - 1]
    raw = np.full(words.shape[:-1], 2 + 2 * size, dtype=np.int32)
    span = 2 + (size * (8 + span_width) + 7) // 8
    dictionary = 2 + unique + (size * (8 + dictionary_width) + 7) // 8
    # Header modes: raw0, exponent-span1, exponent-dictionary2.
    all_costs = np.stack((raw, span, dictionary), axis=-1).astype(np.int32)
    mode = np.argmin(all_costs, axis=-1).astype(np.uint8)
    chosen = np.take_along_axis(all_costs, mode[..., None], axis=-1)[..., 0]
    sign_mantissa = words & np.uint16(0x807F)
    reconstructed = sign_mantissa | (((exponent - low[..., None]) + low[..., None]).astype(np.uint16) << 7)
    assert np.array_equal(reconstructed, words)
    return dict(raw=raw, span=span, dictionary=dictionary, chosen=chosen,
                mode=mode, exponent_span_width=span_width, unique_exponents=unique)
