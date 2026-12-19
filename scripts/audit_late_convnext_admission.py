"""Price late E4M3 admission, reversible staging and fallback on a learned FC2."""

import argparse
from collections import Counter
import gzip
import importlib.util
import json
from itertools import product
from math import ldexp
from pathlib import Path
import struct

from audit_retained_narrow_service import (
    ALIGNMENT, SLOTS, access, beat_frontier, operands, schedule, streaming_record,
)
from conv_lattice_promotion import UNIT, raw_integer
from dyadic_activation_codebook import E4M3FN
from learned_column_observer_inputs import PROTOCOL, ROOT, captured
from retained_bf16_packet import LANES, PREFIX, PREFIX_BYTES, encode_prefix
from replay_wan_retained_packets import align


MODES = ("fixed_bf16", "packed_bf16", "e4m3_prefix")
DIVISORS = (32, 64, 128)
REFERENCE = ROOT / "reports/statistics/2026-12-18-weight-aligned-pilot-cut/replay.py"


def load_reference():
    spec = importlib.util.spec_from_file_location("pilot_reference", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ceildiv(n, d):
    return (n + d - 1) // d


def split_words(row, exponent):
    bits = tuple(struct.unpack("<I", struct.pack("<f", ldexp(x, exponent)))[0] for x in row)
    assert all(word & 65535 == 0 for word in bits)
    words = tuple(word >> 16 for word in bits)
    for value, word in zip(row, words, strict=True):
        assert raw_integer(word) << max(UNIT - exponent, 0) == value << max(exponent - UNIT, 0)
    return tuple(words[i:i + LANES] for i in range(0, len(words), LANES))


def activation_packs(row, exponent):
    packets = split_words(row, exponent)
    scales = [E4M3FN.cover(max(abs(raw_integer(word)) for word in pkt)) for pkt in packets]
    shifts = [scale + UNIT - exponent for scale in scales]
    common = max(0, -min(shifts))
    source = [x << common for x in row]
    low = []
    for i, shift in enumerate(shifts):
        low.extend(E4M3FN.codes_on_lattice(row[i * LANES:(i + 1) * LANES], shift, common))
    residual = [b - a for a, b in zip(source, low, strict=True)]
    return packets, scales, common, source, residual


def outcomes(reference, matrix, bias, epsilon, common, source, residual, pilot_indices, tail_bound, whole_bound):
    dyadic_bias = [b << common for b in bias]
    exact_y = [reference.dot(weight, source) + b for weight, b in zip(matrix, dyadic_bias, strict=True)]
    delta = [reference.dot(weight, residual) for weight in matrix]
    lower = sum(exact_y[index]**2 for index in pilot_indices)
    error_sq = reference.dot(residual, residual)
    upper = min(whole_bound * error_sq, sum(delta[index]**2 for index in pilot_indices) + tail_bound * error_sq)
    assert reference.dot(delta, delta) <= upper
    exact = {d: reference.after_rms(exact_y, delta, epsilon << (2 * common), d) for d in DIVISORS}
    sound = {d: reference.sufficient(lower, upper, d) for d in DIVISORS}
    assert all(not sound[d] or exact[d] for d in DIVISORS)
    return exact, sound


def prefix_wide_spans(record):
    """Memory dependencies of exact read, including the E4M3 prediction and residual."""
    width_flags = record[PREFIX_BYTES]
    width = width_flags & 127
    mask_start = PREFIX_BYTES + 1
    fields_start = mask_start + (32 if width_flags & 128 else 0)
    mask = int.from_bytes(record[mask_start:fields_start], "little")
    tail = fields_start + ceildiv((LANES - mask.bit_count()) * width, 8)
    spans = []
    inlier = escape = 0
    for lane in range(LANES):
        ranges = [(0, 3), (PREFIX_BYTES, fields_start)]
        if (mask >> lane) & 1:
            ranges.append((tail + 2 * escape, tail + 2 * escape + 2))
            escape += 1
        else:
            ranges.append((lane + 3, lane + 4))
            if width:
                ranges.append((fields_start + inlier * width // 8,
                               fields_start + ceildiv((inlier + 1) * width, 8)))
            inlier += 1
        spans.append(tuple(ranges))
    return spans


def packet_paths(packets, scales):
    modes = {key: [] for key in MODES}
    for words, scale in zip(packets, scales, strict=True):
        check = operands(words)
        packed, compact = streaming_record(words, scale)
        exponent_spans = tuple(spans for _, spans in access(packed, compact))
        prefix = encode_prefix(words)
        literal = tuple(((2 * i, 2 * i + 2),) for i in range(LANES))
        wide = {
            "fixed_bf16": (literal, False),
            "packed_bf16": (exponent_spans, compact),
            "e4m3_prefix": (prefix_wide_spans(prefix), True) if not check["e4m3_prefix"][2]
            else (literal, False),
        }
        for key in modes:
            n, narrow_spans, quantized = check[key]
            modes[key].append((align(n, ALIGNMENT), narrow_spans, quantized, *wide[key]))
    return modes


def wide_schedule(rows, bandwidth, lanes, gap):
    """Same staging and read port, with two K128 issues per history packet."""
    port_end = stage_end = 0
    issues = []
    for _, _, _, spans, decode in rows:
        reuse = issues[-2 * SLOTS + 1] + 1 if len(issues) >= 2 * SLOTS else 0
        start = max(port_end, reuse)
        arrivals, _ = beat_frontier(spans, bandwidth, True)
        port_end = start + arrivals[-1]
        if decode:
            served = []
            for index, tick in enumerate(arrivals):
                throughput = served[index - lanes] + 1 if index >= lanes else stage_end + 1
                served.append(max(start + tick + 1, throughput))
            waits = served
            stage_end = waits[-1]
        else:
            waits = [start + tick for tick in arrivals]
        for lane in (LANES // 2 - 1, LANES - 1):
            issues.append(max(waits[lane], issues[-1] + gap if issues else 0))
    return issues[-1]


def preparation(sizes, bandwidth, lanes, duplex):
    # One source read, one pass for packing, and an out-of-place write per packet.
    # Known scale and width are optimistic; the scale/residual search is unpriced.
    read = ceildiv(len(sizes) * LANES * 2, bandwidth)
    write = ceildiv(sum(sizes), bandwidth)
    vector = ceildiv(len(sizes) * LANES, lanes)
    return max(read, write, vector) if duplex else max(read + write, vector)


def storage(sizes):
    live = len(sizes) * LANES * 2
    peak = live
    for size in sizes:
        peak = max(peak, live + size)
        live += size - LANES * 2
    # Common two 256-byte issue slots plus the fixed FP32 accumulator.
    return peak + SLOTS * LANES + LANES * 2


def profiles(modes, pilot_ticks):
    result = {}
    literal = [(0, (), False, tuple(((2 * i, 2 * i + 2),) for i in range(LANES)), False)
               for _ in modes["fixed_bf16"]]
    direct = tuple(((0, 3), (3 + i, 4 + i)) for i in range(LANES))
    direct_sizes = [align(PREFIX_BYTES, ALIGNMENT)] * len(literal)
    for bandwidth, gap in product((32, 128, 256), (1, 8)):
        lanes = 256
        static = wide_schedule(literal, bandwidth, lanes, gap)
        no_fallback_stream = [(*beat_frontier(direct, bandwidth, True), False)] * len(literal)
        static_narrow = schedule(no_fallback_stream, lanes, gap)["last"]
        for key, rows in modes.items():
            sizes = [row[0] for row in rows]
            stream = [(*beat_frontier(spans, bandwidth, True), decoded)
                      for _, spans, decoded, _, _ in rows]
            wide = wide_schedule(rows, bandwidth, lanes, gap)
            narrow = schedule(stream, lanes, gap)["last"]
            for lead, duplex in product((0, 16, 64), (False, True)):
                prep = preparation(sizes, bandwidth, lanes, duplex)
                d = max(0, prep - lead)
                paid = max(0, prep + pilot_ticks - lead)
                paid_overlap = max(0, max(prep, pilot_ticks) - lead)
                direct_tail = max(0, preparation(direct_sizes, bandwidth, lanes, duplex) - lead)
                name = ":".join(map(str, (bandwidth, gap, lead, int(duplex), key)))
                result[name] = dict(capacity=storage(sizes), static=static, wide=d + wide, narrow=d + narrow,
                                    static_narrow=direct_tail + static_narrow,
                                    static_narrow_capacity=storage(direct_sizes),
                                    pilot_wide=paid + wide, pilot_narrow=paid + narrow,
                                    overlap_wide=paid_overlap + wide, overlap_narrow=paid_overlap + narrow,
                                    narrow_ready=narrow, wide_ready=wide, prep=prep)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = load_reference()
    spec = json.loads(PROTOCOL.read_bytes())
    original_indices = [i * 9215 // 47 for i in range(48)]
    held_indices = [(a + b) // 2 for a, b in zip(original_indices, original_indices[1:])]
    matrix, rows, bias, epsilon, meta = captured(
        spec, return_source_exponent=True, selected_rows=original_indices + held_indices)
    gram = reference.gram(matrix)
    order = sorted(range(len(gram)), key=lambda index: (-gram[index][index], index))
    whole = reference.spectral(gram, order)[2]
    tail = reference.spectral(gram, order[4:])[2]
    # Two pilot products, four output coordinates each, 128 scalar terms/tick.
    pilot_ticks = ceildiv(2 * 4 * len(rows[0]), 128)
    results = []
    for index, row in zip(meta["selected"], rows, strict=True):
        packets, scales, common, source, residual = activation_packs(row, meta["source_exponent"])
        exact, sound = outcomes(reference, matrix, bias, epsilon, common, source, residual, order[:4], tail, whole)
        results.append(dict(row=index, exact=exact, pilot=sound, profiles=profiles(packet_paths(packets, scales), pilot_ticks)))
    groups = {"prior": results[:48], "held": results[48:]}
    for key, cohort in groups.items():
        print(key, dict(exact=Counter(d for r in cohort for d in DIVISORS if r["exact"][d]),
                        pilot=Counter(d for r in cohort for d in DIVISORS if r["pilot"][d])), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(groups, separators=(",", ":"), sort_keys=True).encode(), mtime=0))


if __name__ == "__main__":
    main()
