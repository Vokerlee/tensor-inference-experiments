"""Count exact BF16 extensions of symmetric power-of-two INT8 codes."""

from collections import Counter
from hashlib import sha256
import json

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


def cells():
    ideal = ideal_cells()
    rows = []
    for scale in (-24, -16, -8, 0, 8, 16, 24):
        counts = Counter()
        for word in range(65536):
            if (word >> 7) & 255 == 255:
                continue
            code = bf16_code(word, scale)
            if abs(code) <= 127:
                counts[code] += 1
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
    _, activations, _, _, source = captured(json.loads(protocol))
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
        half_bytes = [-( -sum(values) // 8) for values in chunks(per_code, K // 2)]
        extensions.append(dict(row=index, zeros=zeros, suffix_bits=suffix_bits,
                               fallback_bytes=256 + 4 + -(-suffix_bits // 8),
                               raw_bytes=512, half_suffix_bytes=half_bytes))
    return dict(capture=fingerprint, source=source["layer"], rows=extensions)


def study_extensions():
    finite_cells, ideal = cells()
    return dict(cells=finite_cells, ideal_nonzero=ideal, learned=learned_extensions(ideal))
