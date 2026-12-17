"""Encode position-indexed prefixes of the actual finite packet code."""

from math import ceil

import numpy as np

from contrast_operand_lowering import INPUT, cover, quantize, transform
from dyadic_activation_codebook import E2M1, E4M3FN


def symbols(raw, route, fmt, unit, packet_width):
    terms = transform(INPUT, raw) if route == 'temporal-winograd' else raw
    spans = tuple((start, min(start + packet_width, len(terms[0])))
                  for start in range(0, len(terms[0]), packet_width))
    decoded, packed = [], []
    if fmt.startswith('int'):
        magnitude_bits = int(fmt[3:]) - 1
        for row in terms:
            codes = []
            reconstruction = []
            for start, stop in spans:
                packet = row[start:stop]
                stride = cover(packet, magnitude_bits + 1)
                represented = quantize(packet, magnitude_bits + 1)
                codes.extend((int(v < 0) << magnitude_bits) | (abs(v) >> stride) for v in represented)
                reconstruction.extend(represented)
            decoded.append(np.asarray(reconstruction, dtype=float)/unit)
            packed.append(codes)
    else:
        book = {'e2m1': E2M1, 'e4m3': E4M3FN}[fmt]
        lookup = {value: index for index, value in enumerate(book.codes)}
        magnitude_bits = len(lookup).bit_length() - int(len(lookup) & (len(lookup)-1) == 0)
        for row in terms:
            represented, exponent, scales = book.packet_row(row, spans)
            codes = []
            for (start, stop), scale in zip(spans, scales, strict=True):
                shift = scale - book.fraction_bits + exponent
                # The decoded equivalent code identifies both signed zeros.
                codes.extend((int(x < 0) << magnitude_bits) | lookup[abs(x) >> shift]
                             for x in represented[start:stop])
            packed.append(codes)
            decoded.append(np.ldexp(np.asarray(represented, dtype=float), -exponent)/unit)
    return np.asarray(packed, dtype=np.int16), 1 + magnitude_bits, np.asarray(decoded)


def arrival(streams, tag_bits, width, port_bytes, word_lanes=32):
    """One ready word/tick, with packed sideband shared across all streams."""
    ready = 0
    max_pending = 0
    # At tick i expose one word from each stream, then send sideband bits.
    for first in range(0, width, word_lanes):
        ready += streams * tag_bits * min(word_lanes, width-first)
        max_pending = max(max_pending, ready)
        ready = max(0, ready - 8 * port_bytes)
    return dict(payload_bits=streams*tag_bits*width, peak_pending_bits=max_pending,
                extra_ticks=ceil(ready/(8*port_bytes)), words=ceil(width/word_lanes))
