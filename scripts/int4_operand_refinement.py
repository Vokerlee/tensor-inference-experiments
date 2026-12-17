"""Measure four-bit prefix cells, exact fallback and a learned signed guard."""

from hashlib import sha256
import json
import struct

from bf16_operand_extension import (
    bf16_code, cells_index, decode_packet, encode_packet, ideal_cells, original_words,
)
from learned_gemm_causal_scales import PROTOCOL, captured, compile_kernel, dot, tail_kernel
from ltx_resident_context_replay import ROOT, parent
from paired_prefix_bound import pair_energy, prefix_dyadic, scaled
from parametric_receiver_admission import budget_coefficients, covered


CAPTURE = ROOT / "reports/statistics/2026-12-17-paired-prefix-bound"


def covering_int4(words):
    peak = max(word & 0x7fff for word in words)
    if not peak:
        return 0
    scale = max(1, peak >> 7) - 131
    while bf16_code(peak, scale) > 7:
        scale += 1
    return scale


def nibble_packet(words, scale, table):
    wide_prefix, suffix = encode_packet(words, scale, table)
    codes = tuple(code for (code,) in struct.iter_unpack("<b", wide_prefix[4:]))
    assert len(codes) % 2 == 0 and all(abs(code) <= 7 for code in codes)
    payload = bytes((left & 15) | ((right & 15) << 4)
                    for left, right in zip(codes[::2], codes[1::2], strict=True))
    packet = wide_prefix[:4] + payload
    restored_codes = [v if v < 8 else v - 16 for byte in packet[4:] for v in (byte & 15, byte >> 4)]
    restored_prefix = packet[:4] + struct.pack(f"<{len(restored_codes)}b", *restored_codes)
    assert restored_prefix == wide_prefix
    assert decode_packet(restored_prefix, suffix, table) == tuple(words)
    return codes, len(packet), len(suffix)


def study():
    past, identity = parent(CAPTURE, "report.json.gz")
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    weights, inputs, _, _, source = captured(spec)
    assert source["selected"] == past["gemm"]["selected"] and source["layer"] == past["gemm"]["layer"]
    raw_words, input_power = original_words(spec, source["selected"], inputs)
    reference = next(row for row in past["gemm"]["cases"] if row["prefix"] == 2)
    spectral = reference["spectral_window"]["upper"]
    kernel = tail_kernel(compile_kernel(weights, "lane"), 2)
    int8_exponents = {}
    for pair in reference["pairs"]:
        for index, recipe in zip((pair["left"], pair["right"]), pair["exponents"], strict=True):
            shift, = recipe
            assert index not in int8_exponents or int8_exponents[index] == shift
            int8_exponents[index] = shift
    table = cells_index(ideal_cells())
    rows, residuals = [], []
    for index, source_row in enumerate(inputs):
        words = raw_words[index][512:]
        scale = covering_int4(words)
        codes, prefix, suffix = nibble_packet(words, scale, table)
        int8_prefix, int8_suffix = encode_packet(words, input_power + int8_exponents[index], table)
        before = tuple(source_row[512:])
        delta = scale - input_power
        extra = max(0, -delta)
        residual = tuple((q << (delta + extra)) - (x << extra) for q, x in zip(codes, before, strict=True))
        residuals.append(dict(extra=extra, bound=spectral * dot(residual, residual),
                              actual=sum(dot(w, residual)**2 for w in kernel.matrix)))
        rows.append(dict(row=index, scale=scale, zeros=codes.count(0), int4_prefix=prefix, int4_suffix=suffix,
                         int8_total=len(int8_prefix) + len(int8_suffix), int4_total=prefix + suffix,
                         peak_code=max(map(abs, codes))))
    decisions = []
    for pair in reference["pairs"]:
        cell = residuals[pair["right"]]
        energy = pair["energy"]
        shift = 1 << (cell["extra"] * 2)
        ref = scaled(energy["reference"], shift)
        tail = scaled(energy["tight_tail_bound"], shift)
        anchor = scaled(energy["anchor"], shift)
        truths = []
        for k in (32, 64, 128):
            measured = covered((budget_coefficients(ref, (cell["actual"], 0, 0), k),), 0, 1)
            accepted = prefix_dyadic(anchor, tail, (cell["bound"], 0, 0), k, 0, 1, 4, payload_bits=30)
            int8 = next(v for v in pair["protected_first"]["choices"]
                        if (v["divisor"], v["low"], v["high"]) == (k, 0, 1))["fixed30"]["4"]
            assert not accepted or measured
            truths.append(dict(divisor=k, int4_guard=accepted, int4_actual=measured, int8_guard=int8))
        decisions.append(dict(left=pair["left"], right=pair["right"], pairing=pair["pairing"], decisions=truths))
    assert len(rows) == len(decisions) == 48
    return dict(capture=identity, protocol=sha256(protocol).hexdigest(), rows=rows, diagonal_positive=decisions)
