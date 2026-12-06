"""Code-only L1 metadata for conservative additional-alignment decisions.

This controls error relative to an already POT8 encoded window, excluding birth
quantization, weights and network propagation. Cauchy's norm bound is standard.
The proposed packed13-bit fields fit one16-bit word: signedE9 and logL1/ZERO4.
Abs/reduction/header work is paid; no square tap, residual tap or receiving GEMM
is needed. Numerical array storage is not a synthesized producer pipeline.
"""

from dataclasses import dataclass

import numpy as np

from winograd_headroom_policy import scaled

ZERO = 15


def fields(packets):
    if packets.dtype != np.uint16 or np.any(packets >> 13):
        raise ValueError("UINT16 packets with three reserved zero bits required")
    exponent = (packets & 511).astype(np.int32)
    exponent = np.where(exponent >= 256, exponent - 512, exponent)
    logarithm = ((packets >> 9) & 15).astype(np.int32)
    if np.any((exponent < -139) | (exponent > 122)) or np.any(
        (logarithm != ZERO) & ((logarithm < 6) | (logarithm > 13))
    ):
        raise ValueError("finite BF16 containing-POT8 metadata required")
    return exponent, logarithm


def packets(codes, exponents):
    if (
        codes.dtype != np.int8
        or codes.ndim < 2
        or codes.shape[-1] != 128
        or exponents.dtype != np.int32
        or exponents.shape != codes.shape[:-1]
        or np.any(codes == -128)
    ):
        raise ValueError("128 symmetric I8 codes and matching I32 exponents required")
    magnitude = np.abs(codes.astype(np.int16))
    peak = magnitude.max(-1)
    if np.any((peak != 0) & (peak < 64)):
        raise ValueError("a nonzero containing-POT8 cell must have peak at least64")
    total = magnitude.sum(-1, dtype=np.int32)
    logarithm = np.zeros(total.shape, np.int32)
    for bit in range(14):
        logarithm = np.where(total >= (1 << bit), bit, logarithm)
    logarithm = np.where(total == 0, ZERO, logarithm)
    result = ((exponents & 511) | (logarithm << 9)).astype(np.uint16)
    # Validate before a masked exponent could silently wrap an invalid input.
    if np.any((exponents < -139) | (exponents > 122)):
        raise ValueError("finite BF16 exponent required")
    fields(result)
    return result


@dataclass(frozen=True)
class AlignmentCertificate:
    reference_exponent: int
    energy_lower_q32: int
    alignment_upper_q32: int

    def accepts(self, tolerance_bits):
        if type(tolerance_bits) is not int or tolerance_bits not in range(1, 16):
            raise ValueError("a relative tolerance2**(-p), p in1..15, required")
        # Avoid left-shifting/multiplying the numerator beyond UINT64.
        return self.alignment_upper_q32 <= self.energy_lower_q32 >> (2 * tolerance_bits)


def certificate(headers, headroom):
    if (
        headers.ndim != 1
        or not 1 <= len(headers) <= 32
        or type(headroom) is not int
        or headroom not in range(7)
    ):
        raise ValueError("one window of1..32 cells and h in0..6 required")
    exponents, logarithms = fields(headers)
    live = logarithms != ZERO
    if not live.any():
        return AlignmentCertificate(0, 0, 0)
    anchor = int(exponents[live].max())
    reference = max(int(exponents[live].min()), anchor - headroom)
    lower = upper = 0
    for exponent, logarithm in zip(exponents[live], logarithms[live], strict=True):
        exponent, logarithm = int(exponent), int(logarithm)
        # L1 >=2**logL1; ||q||2² >= L1²/128. Also peak>=64.
        # Combining both known bounds needs no additional observer field.
        lower += scaled(
            max(64**2, 1 << (2 * logarithm - 7)), 2 * (exponent - anchor), upper=False
        )
        if exponent < reference:
            # ||q||2² <=127*L1 and L1 <=2**(logL1+1)-1.
            code_energy_upper = min(128 * 127**2, 127 * ((1 << (logarithm + 1)) - 1))
            upper += min(
                scaled(32, 2 * (reference - anchor), upper=True),
                scaled(code_energy_upper, 2 * (exponent - anchor), upper=True),
            )
    if max(lower, upper) >= 1 << 64:
        raise AssertionError("certificate exceeded UINT64")
    return AlignmentCertificate(reference, lower, upper)


def select(headers, tolerance_bits):
    """Smallest certified h; -1 is an explicit unavailable-bound outcome."""
    for h in range(7):
        result = certificate(headers, h)
        if result.accepts(tolerance_bits):
            return h, result
    return -1, None
