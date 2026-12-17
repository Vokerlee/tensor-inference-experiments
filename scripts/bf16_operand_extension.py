"""Count exact BF16 extensions of symmetric power-of-two INT8 codes."""

from collections import Counter
from hashlib import sha256
import io
import json
import struct
from zipfile import ZipFile

from learned_column_observer_inputs import bf16, checked, fixed, npy
from learned_gemm_causal_scales import PROTOCOL, captured, chunks, encode, K
from ltx_resident_context_replay import ROOT, parent


PREFIX = ROOT / "reports/statistics/2026-12-17-paired-prefix-bound"


def rounded(significand, shift):
    """Integer nearest-even rounding of a nonnegative significand times 2**shift."""
    if shift >= 0:
        return significand << shift
    denominator = 1 << -shift
    base, tail = divmod(significand, denominator)
    return base + (2 * tail > denominator or (2 * tail == denominator and base % 2))


def bf16_code(word, scale):
    """Return the symmetric unclipped code for one finite BF16 bit pattern."""
    exponent = (word >> 7) & 255
    assert exponent < 255
    sign = -1 if word & 0x8000 else 1
    fraction = word & 127
    significand = fraction + (128 if exponent else 0)
    power = max(exponent, 1) - 134
    return sign * rounded(significand, power - scale)


def ideal_cells():
    """Upper cells for nonzero codes even before restricting the exponent range."""
    positives = Counter()
    # Nonzero admissible values relative to the scale are strictly
    # between 0.5 and 127.5. This includes every possible normal bin.
    for exponent in range(-1, 7):
        for significand in range(128, 256):
            value = rounded(significand, exponent - 7)
            if 1 <= value <= 127:
                positives[value] += 1
    assert max(positives.values()) < 256 and len(positives) == 127
    return positives



def cells_index(counts):
    bases = {}
    for exponent in range(-1, 7):
        for significand in range(128, 256):
            idx = (exponent + 1) * 128 + significand - 128
            value = rounded(significand, exponent - 7)
            if value in counts:
                base = bases.setdefault(value, idx)
                assert base <= idx < base + counts[value]
    return {code: (bases[code], (count - 1).bit_length(), count) for code, count in counts.items()}


def extension_index(word, scale, code, table):
    if not code:
        return word, 16
    exponent = (word >> 7) & 255
    mantissa = word & 127
    if not exponent:
        shift = 8 - mantissa.bit_length()
        mantissa = (mantissa << shift) - 128
        exponent = 1 - shift
    relative = exponent - 127 - scale
    idx = (relative + 1) * 128 + mantissa
    base, width, count = table[abs(code)]
    offset = idx - base
    assert 0 <= offset < count
    return offset, width


def recover_word(code, value, scale, table):
    if not code:
        assert bf16_code(value, scale) == 0
        return value
    base, _, count = table[abs(code)]
    assert 0 <= value < count
    relative, fraction = divmod(base + value, 128)
    exponent = relative - 1 + scale + 127
    sign = 0x8000 if code < 0 else 0
    assert exponent <= 254
    if exponent >= 1:
        return sign | (exponent << 7) | fraction
    mantissa, rest = divmod(128 + fraction, 1 << (1 - exponent))
    assert not rest and 0 < mantissa < 128
    return sign | mantissa


def encode_packet(words, scale, table):
    codes = tuple(bf16_code(word, scale) for word in words)
    assert all(abs(q) <= 127 for q in codes)
    prefix = struct.pack("<i", scale) + struct.pack(f"<{len(codes)}b", *codes)
    encoded = offset = 0
    for word, code in zip(words, codes, strict=True):
        index, width = extension_index(word, scale, code, table)
        encoded |= index << offset
        offset += width
    return prefix, encoded.to_bytes(-(-offset // 8), "little")


def decode_packet(prefix, suffix, table):
    scale, = struct.unpack_from("<i", prefix)
    codes = tuple(code for (code,) in struct.iter_unpack("<b", prefix[4:]))
    value = int.from_bytes(suffix, "little")
    restored = []
    used = 0
    for code in codes:
        width = 16 if not code else table[abs(code)][1]
        index = value & ((1 << width) - 1)
        restored.append(recover_word(code, index, scale, table))
        value >>= width
        used += width
    assert not value and len(suffix) == -(-used // 8)
    return tuple(restored)


def original_words(spec, selected, activations):
    blob = checked(spec["native_archive"], spec["native_archive_sha256"])
    with ZipFile(io.BytesIO(blob)) as archive:
        header, data = npy(archive.read("source.npy"))
    assert header["shape"] == (9216, 768) and header["descr"] == "<f4"
    source = [[bf16(x) for x in struct.unpack_from("<768f", data, index * 768 * 4)] for index in selected]
    integers, exponent = fixed(source)
    assert integers == activations
    return [[struct.unpack("<I", struct.pack("<f", x))[0] >> 16 for x in row] for row in source], exponent

def cells():
    ideal = ideal_cells()
    table = cells_index(ideal)
    rows = []
    for scale in (-24, -16, -8, 0, 8, 16, 24):
        counts = Counter()
        for word in range(65536):
            if (word >> 7) & 255 == 255:
                continue
            code = bf16_code(word, scale)
            if abs(code) <= 127:
                counts[code] += 1
                index, _ = extension_index(word, scale, code, table)
                assert recover_word(code, index, scale, table) == word
        assert counts[0] > 256 and counts[0] % 2 == 0
        assert all(counts[code] == counts[-code] <= ideal[code] for code in ideal)
        rows.append(dict(scale_power=scale, zero_patterns=counts[0],
                         zero_extension_bits=(counts[0] - 1).bit_length(),
                         largest_nonzero=max(counts[q] for q in counts if q),
                         admissible_patterns=sum(counts.values())))
    # At unit step, 0.5 ties to zero and the nonzero opposite signs
    # choose opposite codes. The two signed zeros remain different words.
    assert bf16_code(0x3F00, 0) == bf16_code(0, 0) == bf16_code(0x8000, 0) == 0
    assert bf16_code(0x3FC0, 0) == 2 and bf16_code(0xBFC0, 0) == -2
    return rows, ideal


def learned_extensions(ideal):
    archived, fingerprint = parent(PREFIX, "report.json.gz")
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    _, activations, _, _, source = captured(spec)
    raw, input_exponent = original_words(spec, source["selected"], activations)
    table = cells_index(ideal)
    pairs = next(row["pairs"] for row in archived["gemm"]["cases"] if row["prefix"] == 2)
    scales = {}
    for pair in pairs:
        for index, recipe in zip((pair["left"], pair["right"]), pair["exponents"], strict=True):
            shift, = recipe
            if index in scales:
                assert scales[index] == shift
            scales[index] = shift
    assert len(activations) == len(scales) == 48
    extensions = []
    for index, row in enumerate(activations):
        block, = chunks(row[2 * K:], K)
        codes = encode(block, scales[index])
        assert all(abs(q) <= 127 for q in codes)
        zeros = codes.count(0)
        # Exact restoration can store a raw original for zeros, and an
        # index in the fixed-scale finite BF16 cell for other codes.
        # Cell sizes are bounded by the ideal exponent-unrestricted cell.
        per_code = [16 if q == 0 else (ideal[abs(q)] - 1).bit_length() for q in codes]
        suffix_bits = sum(per_code)
        half_bytes = [-(-sum(values) // 8) for values in chunks(per_code, K // 2)]
        words = tuple(raw[index][2 * K:])
        prefix_bytes, suffix_bytes = encode_packet(words, input_exponent + scales[index], table)
        assert tuple(q for (q,) in struct.iter_unpack("<b", prefix_bytes[4:])) == tuple(codes)
        assert len(prefix_bytes) == 260 and len(suffix_bytes) == -(-suffix_bits // 8)
        assert decode_packet(prefix_bytes, suffix_bytes, table) == words
        half_packets = [encode_packet(half, input_exponent + scales[index], table) for half in chunks(words, K // 2)]
        assert [len(suffix) for _, suffix in half_packets] == half_bytes
        assert all(decode_packet(packet, suffix, table) == half for (packet, suffix), half in
                   zip(half_packets, chunks(words, K // 2), strict=True))
        extensions.append(dict(row=index, zeros=zeros, suffix_bits=suffix_bits,
                               fallback_bytes=256 + 4 + -(-suffix_bits // 8),
                               raw_bytes=512, half_suffix_bytes=half_bytes))
    return dict(capture=fingerprint, source=source["layer"], bit_exact_blocks=len(extensions), bit_exact_halves=2 * len(extensions), rows=extensions)


def study_extensions():
    finite_cells, ideal = cells()
    return dict(cells=finite_cells, ideal_nonzero=ideal, learned=learned_extensions(ideal))
