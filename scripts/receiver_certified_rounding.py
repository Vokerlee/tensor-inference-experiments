"""Exact reference for adjacent rounding under a receiving-error certificate.

This module computes finite threshold counts, not a PRNG or a device kernel.
The caller supplies a sound receiver descriptor and fresh pairwise-independent
uniform words. Source-distribution calibration is not part of this interface.
"""

from bisect import bisect_left
from fractions import Fraction
import struct


def e4_value(code: int) -> Fraction:
    """Decode an E4M3FN byte; reject its NaN encoding."""
    magnitude = code & 127
    if magnitude == 127:
        raise ValueError("E4 NaN has no real decoding")
    exponent, mantissa = divmod(magnitude, 8)
    value = (Fraction(mantissa, 512) if exponent == 0 else
             Fraction(8 + mantissa) * Fraction(2) ** (exponent - 10))
    return -value if code & 128 else value


POSITIVE_E4 = tuple(e4_value(code) for code in range(127))


def bf16_value(word: int) -> Fraction:
    """Read an exact finite BF16 source, including either signed zero."""
    if not 0 <= word <= 65535 or (word & 0x7F80) == 0x7F80:
        raise ValueError("a finite BF16 word is required")
    value = struct.unpack(">f", struct.pack(">I", word << 16))[0]
    return Fraction(value)


def native_cell(word: int, scale: Fraction) -> dict:
    """Return the containing decoded cell at a supplied scale, without clipping."""
    if scale <= 0:
        raise ValueError("positive scale required")
    source = bf16_value(word)
    magnitude = abs(source) / scale
    if magnitude > POSITIVE_E4[-1]:
        raise ValueError("source exceeds the declared E4 range")
    sign = 128 if word & 32768 else 0
    upper = bisect_left(POSITIVE_E4, magnitude)
    normalized = float(magnitude)
    normalized = -normalized if sign else normalized
    normalized_word = struct.unpack(">I", struct.pack(">f", normalized))[0]
    if Fraction(struct.unpack(">f", struct.pack(">I", normalized_word))[0]) != source / scale:
        raise ValueError("normalization was not exact FP32")
    if POSITIVE_E4[upper] == magnitude:
        return {"source": source, "rn": upper | sign, "other": None,
                "delta": Fraction(0), "gap": Fraction(0),
                "normalized_fp32": normalized_word}
    lower = upper - 1
    nearest = min((lower, upper), key=lambda code:
                  (abs(POSITIVE_E4[code] - magnitude), code & 1))
    other = upper if nearest == lower else lower
    return {"source": source, "rn": nearest | sign, "other": other | sign,
            "delta": abs(e4_value(nearest | sign) * scale - source),
            "gap": (POSITIVE_E4[upper] - POSITIVE_E4[lower]) * scale,
            "normalized_fp32": normalized_word}


def certificate(delta: Fraction, gap: Fraction, h: Fraction, g: Fraction,
                count: int, population: int) -> Fraction:
    probability = Fraction(count, population)
    return (h * (delta - gap * probability) ** 2 +
            g * gap ** 2 * probability * (1 - probability))


def threshold_count(delta: Fraction, gap: Fraction, h: Fraction,
                    g: Fraction, bits: int) -> int:
    """Minimize the certificate over ALL counts in the finite word alphabet."""
    if not 0 <= g <= h or bits < 1:
        raise ValueError("need h >= g >= 0 and a positive word width")
    if not 0 <= delta <= gap / 2:
        raise ValueError("nearest-cell distance is outside its domain")
    if delta == 0 or h == g:
        return 0
    optimum = max(Fraction(0), (h * delta - g * gap / 2) / ((h - g) * gap))
    population = 1 << bits
    target = population * optimum
    below = target.numerator // target.denominator
    counts = {max(0, min(population, below)), max(0, min(population, below + 1))}
    return min(counts, key=lambda count:
               (certificate(delta, gap, h, g, count, population), count))


def scalar_record(word: int, scale: Fraction, ratio: Fraction, bits: int) -> dict:
    record = {"kind": "scalar", "word": word, "scale": str(scale),
              "rho": str(ratio), "bits": bits}
    try:
        cell = native_cell(word, scale)
    except ValueError:
        return dict(record, status="guard")
    delta, gap = cell["delta"], cell["gap"]
    population = 1 << bits
    count = threshold_count(delta, gap, ratio, Fraction(1), bits)
    sr_count = round(population * delta / gap) if gap else 0
    return dict(record, status="ok", rn=cell["rn"], other=cell["other"],
                normalized_fp32=cell["normalized_fp32"], n=count,
                bound=str(certificate(delta, gap, ratio, Fraction(1), count, population)),
                rn_bound=str(certificate(delta, gap, ratio, Fraction(1), 0, population)),
                sr_n=sr_count,
                sr_bound=str(certificate(delta, gap, ratio, Fraction(1), sr_count, population)))


def receiver_record(case: dict) -> dict:
    """Exact receiving second moments; never used by the conversion primitive."""
    scale, h, g = (Fraction(case[key]) for key in ("scale", "h", "g"))
    cells = [native_cell(int(word, 16), scale) for word in case["words"]]
    population = 1 << case["bits"]
    candidate = [threshold_count(c["delta"], c["gap"], h, g, case["bits"]) for c in cells]
    sr = [round(population * c["delta"] / c["gap"]) if c["gap"] else 0 for c in cells]
    result = {"kind": "receiver", "name": case["name"], "candidate_counts": candidate}
    for mode, counts in (("rn", [0] * len(cells)), ("sr", sr), ("candidate", candidate)):
        probabilities = [Fraction(n, population) for n in counts]
        residuals = [e4_value(c["rn"]) * scale - c["source"] for c in cells]
        changes = [(e4_value(c["other"]) - e4_value(c["rn"])) * scale
                   if c["other"] is not None else Fraction(0) for c in cells]
        means = [r + change * p for r, change, p in zip(residuals, changes, probabilities)]
        variances = [change ** 2 * p * (1 - p) for change, p in zip(changes, probabilities)]
        loss = sum(sum(Fraction(w) * mu for w, mu in zip(row, means)) ** 2 +
                   sum(Fraction(w) ** 2 * variance for w, variance in zip(row, variances))
                   for row in case["W"])
        bound = sum(certificate(c["delta"], c["gap"], h, g, n, population)
                    for c, n in zip(cells, counts))
        result.update({mode + "_loss": str(loss), mode + "_bound": str(bound),
                       mode + "_admit": bound <= Fraction(case["budget"])})
    if "coordinated_codes" in case:
        errors = [e4_value(code) * scale - c["source"]
                  for code, c in zip(case["coordinated_codes"], cells)]
        result["coordinated_loss"] = str(sum(
            sum(Fraction(w) * e for w, e in zip(row, errors)) ** 2 for row in case["W"]))
    return result
