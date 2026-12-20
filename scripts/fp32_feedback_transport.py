"""Measure exact FP32 checkpoint transport on two retained matrix contractions."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import struct
import zlib

import numpy as np

from audit_convolution_overlap_error import PROTOCOL, files, fixed_padding
from feedback_exact_lanes import (
    BLOCKS, CUTS, DIRECT, K, N, PATTERNS, POSITIONS, TILE_K, dot_segment,
    get_weights, load, operands, restore_units, wan_advance, window_inputs,
)
from retained_bf16_packet import pack, unpack


BEAT = 256
FRACTION = (1 << 23) - 1
LOW = (1 << 24) - 1


def word_bytes(words):
    return struct.pack(f"<{len(words)}I", *words)


def words_of(row):
    return tuple(map(int, row.view(np.uint32)))


def record_size(lanes, bits, inliers):
    return 3 + (inliers * bits + 7) // 8 + (0 if inliers == lanes else
                                           (lanes + 7) // 8 + 4 * (lanes - inliers))


def patch(words, codes, bits, base):
    mask = sum(1 << i for i, code in enumerate(codes) if code is None)
    bitmap_bytes = (len(words) + 7) // 8 if mask else 0
    data = pack([code for code in codes if code is not None], bits)
    tail = word_bytes([word for i, word in enumerate(words) if (mask >> i) & 1])
    return struct.pack("<Bh", bits | (128 if mask else 0), base) + mask.to_bytes(bitmap_bytes, "little") + data + tail


def restore_patch(payload, lanes, decode):
    flags, base = struct.unpack_from("<Bh", payload)
    bits = flags & 127
    head = 3 + ((lanes + 7) // 8 if flags & 128 else 0)
    mask = int.from_bytes(payload[3:head], "little")
    count = lanes - mask.bit_count()
    end = head + (count * bits + 7) // 8
    encoded = iter(unpack(payload[head:end], count, bits))
    raw = iter(struct.unpack(f"<{lanes - count}I", payload[end:]))
    return tuple(next(raw) if (mask >> i) & 1 else decode(next(encoded), base) for i in range(lanes))


def exponent_frame(words):
    exps = [(word >> 23) & 255 for word in words]
    freq = Counter(exps)
    best = None
    size = 4 * len(words)
    for extra in range(8):
        limit = 1 << extra
        bits = 24 + extra
        for base in freq:
            count = sum(freq.get(e, 0) for e in range(base, min(256, base + limit)))
            cost = record_size(len(words), bits, count)
            if cost < size:
                best = (bits, base, limit)
                size = cost
    if best is not None:
        bits, base, limit = best
        values = [((e - base) << 24) | (word & FRACTION) | ((word >> 8) & (1 << 23))
                  if 0 <= e - base < limit else None for word, e in zip(words, exps, strict=True)]
        payload = patch(words, values, bits, base)
        assert len(payload) == size
        assert restore_patch(payload, len(words), lambda code, origin: (
                ((code >> 24) + origin) << 23 | (code & FRACTION) | ((code & (1 << 23)) << 8)
            )) == words
    return size


def integer_terms(word):
    exponent = (word >> 23) & 255
    mantissa = (word & FRACTION) | ((1 << 23) if exponent else 0)
    if exponent == 255 or word == 1 << 31:
        return None
    if not mantissa:
        return 0, 0
    zeros = (mantissa & -mantissa).bit_length() - 1
    significand = mantissa >> zeros
    return significand, max(1, exponent) - 150 + zeros


def lattice_frame(words):
    parts = [integer_terms(word) for word in words]
    ranges = Counter((low, low + value.bit_length() - 1)
                     for part in parts if part and (value := part[0]) for low in (part[1],))
    zero_count = words.count(0)
    best, size = None, 4 * len(words)
    for width in range(1, 32):
        # The signed magnitude occupies width bits, including the sign.
        eligible = Counter()
        for (low, high), count in ranges.items():
            first = high - width + 2
            if first <= low:
                eligible[first] += count
                eligible[low + 1] -= count
        active = zero_count
        for base, delta in sorted(eligible.items()) or [(0, 0)]:
            active += delta
            cost = record_size(len(words), width, active)
            if cost < size:
                best = (width, base)
                size = cost
    if best is not None:
        width, base = best
        values = []
        for word, part in zip(words, parts, strict=True):
            if not word:
                values.append(0)
            elif (part is None or part[1] < base
                  or part[0].bit_length() + part[1] - base >= width):
                values.append(None)
            else:
                values.append((part[0] << (part[1] - base + 1)) | (word >> 31))
        payload = patch(words, values, width, base)
        assert len(payload) == size

        def decode(code, origin):
            value = np.float32(((-1) ** (code & 1)) * (code >> 1) * 2.0**origin)
            return int(value.view(np.uint32))

        assert restore_patch(payload, len(words), decode) == words
    return size


def masks_for(rows):
    anchor = rows[0]
    masks = [0] * len(anchor)
    for row in rows:
        masks = [mask | (ref ^ word) for mask, ref, word in zip(masks, anchor, row, strict=True)]
    return anchor, tuple(masks)


def static_frame(words, anchor, masks):
    codes = [ref ^ word for ref, word in zip(anchor, words, strict=True)]
    if any(code & ~mask for code, mask in zip(codes, masks, strict=True)):
        return 4 * len(words)
    packed = 0
    width = 0
    for code, varying in zip(codes, masks, strict=True):
        while varying:
            bit = varying & -varying
            packed |= (bool(code & bit) << width)
            varying ^= bit
            width += 1
    payload = packed.to_bytes((width + 7) // 8, "little")
    restored = []
    packed = int.from_bytes(payload, "little")
    for word, varying in zip(anchor, masks, strict=True):
        while varying:
            bit = varying & -varying
            if packed & 1:
                word ^= bit
            packed >>= 1
            varying ^= bit
        restored.append(word)
    assert tuple(restored) == words
    return len(payload)


def evaluate(states, calibration, structural_zeros=None):
    words = [words_of(row) for row in states]
    anchor, masks = masks_for(words[:calibration])
    packed_bits = sum(mask.bit_count() for mask in masks)
    results = []
    if structural_zeros is None:
        structural_zeros = [False] * len(words)
    for row, structural_zero in zip(words, structural_zeros, strict=True):
        assert not structural_zero or not any(row)
        raw = word_bytes(row)
        exponent = exponent_frame(row)
        lattice = lattice_frame(row)
        transposed = b"".join(raw[i::4] for i in range(4))
        compressed = zlib.compress(transposed, level=1)
        assert zlib.decompress(compressed) == transposed
        result = dict(raw=len(raw), exponent=exponent, lattice=lattice,
                      static=static_frame(row, anchor, masks), software=min(len(compressed), len(raw)),
                      zero=not any(row), structural_zero=bool(structural_zero))
        results.append(result)
    return dict(calibration_rows=calibration, static_table_bytes=8 * len(words[0]),
                static_varying_bits=packed_bits, rows=results)


def grn():
    for index in BLOCKS:
        archive = load(index, POSITIONS)
        weights, x, _ = operands(archive)
        weight = restore_units(weights, -149).astype(np.float64)
        lhs = restore_units(x, -149)
        cuts = tuple(CUTS)
        state = np.zeros((len(lhs), N), dtype=np.float32)
        start = 0
        for cut in cuts:
            state = dot_segment(lhs, weight, start, cut, state)
            yield dict(block=index, cut=cut, operand_sha256=archive[-1],
                       **evaluate(state, len(lhs) // 2))
            start = cut
        assert cuts[-1] < K


def wan():
    cuts = sorted({i * TILE_K for name in ("twice_8_16", "twice_24_32") for i in PATTERNS[name]})
    protocol = json.loads(PROTOCOL.read_bytes())
    frozen = files(protocol)
    report = json.loads(gzip.decompress(frozen[protocol["capture"] + "/report.json.gz"]))
    captures = {}
    for call, position, raw, blob in window_inputs():
        source = raw[DIRECT].reshape(4, -1)
        valid_taps = fixed_padding(report["calls"][call], position)[DIRECT].reshape(4, -1)
        valid_lanes = np.repeat(valid_taps, 256, axis=1)
        assert not source[~valid_lanes].any()
        weight = get_weights(blob, 128).transpose(2, 0, 1, 3).reshape(128, -1)
        terms = source.T[:cuts[-1], :, None] * weight.T[:cuts[-1], None, :]
        state = np.zeros((4, 128), dtype=np.float32)
        start = 0
        for cut in cuts:
            state = wan_advance(terms, start, cut, state)
            geometry_zeros = ~valid_lanes[:, :cut].any(axis=1)
            captures.setdefault((call, cut), []).append((position, state, geometry_zeros))
            start = cut
    for (call, cut), cohort in sorted(captures.items()):
        positions, grids, geometry_zeros = zip(*cohort, strict=True)
        yield dict(call=call, cut=cut, positions=positions,
                   **evaluate(np.concatenate(grids), 4 * ((len(grids) + 1) // 2),
                              np.concatenate(geometry_zeros)))


def self_check():
    words = (0, 0x80000000, 1, 0x80000001, 0x7f800000, 0x7fc00042) + (0x40700000,) * 90
    assert exponent_frame(words) < len(words) * 4
    assert lattice_frame(words) < BEAT
    anchor, masks = masks_for([words])
    assert static_frame(words, anchor, masks) == 0
    assert static_frame((1, *words[1:]), anchor, masks) == len(words) * 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=["grn", "wan"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    self_check()
    results = list(grn() if args.case == "grn" else wan())
    args.output.write_text(json.dumps(dict(beat=BEAT, case=args.case, records=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
