"""Guarded known-zero F2 plane elision, a strong comparison baseline.

Nearest2 replication followed by F2 yields seven zero planes when the source
representation preserves equal copies. Inspect authoritative encoded codes;
never assume that independently quantized copies retained this property.
"""

from math import ceil

import torch

from integer_winograd import IntegerWeights, multiply_encoded


KEPT = tuple(4 * row + column for row in (0, 1, 3) for column in (0, 1, 3))
OMITTED = tuple(index for index in range(16) if index not in KEPT)


def products(codes: torch.Tensor, exponents: torch.Tensor, weights: IntegerWeights,
             *, mode: str = "auto") -> tuple[torch.Tensor, dict]:
    """Consume nine planes only after a seven-plane exact zero-code guard.

    off executes all sixteen. on rejects a violated support contract. auto
    falls back to all sixteen when any nominally omitted code is nonzero.
    This batch-wide guard is intentionally conservative; irregular per-vector
    skipping, compaction, bank scheduling and hardware timing are not modeled.
    """
    if (mode not in ("on", "off", "auto") or codes.ndim != 3 or codes.shape[0] != 16
            or weights.codes.ndim != 3 or weights.codes.shape[0] != 16 or weights.block not in (128, 256)):
        raise ValueError("sixteen F2 planes, physical K128/256 and explicit elision mode required")
    # Validate the full input domain, including the planes we might omit. In
    # particular, invalid scales must not become silently acceptable by elision.
    if (codes.dtype != torch.int8 or exponents.dtype != torch.int32
            or min(codes.shape) < 1 or codes.shape[2] % weights.block
            or codes.shape[2] != weights.codes.shape[1]
            or exponents.shape != (*codes.shape[:2], codes.shape[2] // weights.block)
            or weights.exponents.shape != (16, codes.shape[2] // weights.block, weights.codes.shape[-1])
            or codes.device != exponents.device or codes.device != weights.codes.device
            or weights.exponents.device != codes.device or weights.codes.dtype != torch.int8
            or weights.exponents.dtype != torch.int32
            or (codes == -128).any() or (weights.codes == -128).any()):
        raise ValueError("compatible symmetric code/scale shapes required")
    for scale_exponents in (exponents, weights.exponents):
        scales = torch.ldexp(torch.ones_like(scale_exponents, dtype=torch.float32), scale_exponents)
        if not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("all scales must remain finite and positive, including omitted planes")
    violations = int(codes[list(OMITTED)].ne(0).sum()) if mode != "off" else None
    eligible = violations == 0
    if mode == "on" and not eligible:
        raise ValueError("replication support contract violated by encoded source")
    selected = 9 if mode != "off" and eligible else 16
    if selected == 9:
        indices = list(KEPT)
        reduced = IntegerWeights(weights.codes[indices], weights.exponents[indices],
                                 weights.channels, weights.block)
        partial = multiply_encoded(codes[indices], exponents[indices], reduced)
        output = partial.new_zeros((16, *partial.shape[1:]))
        output[indices] = partial
    else:
        output = multiply_encoded(codes, exponents, weights)
    vectors_per_plane = codes.shape[1] * (codes.shape[2] // weights.block) * ceil(weights.codes.shape[-1] / 128)
    return output, {
        "mode": mode, "executed_planes": selected, "dense_planes": 16,
        "support_guard_nonzero_codes": violations,
        "dense_partial_vectors": 16 * vectors_per_plane,
        "executed_partial_vectors": selected * vectors_per_plane,
        "elided_partial_vectors": (16 - selected) * vectors_per_plane,
        "guard_code_values_inspected": 0 if mode == "off" else 7 * codes.shape[1] * codes.shape[2],
        "retained_operand_payload_bytes_int8": selected * codes.shape[1] * codes.shape[2],
        "retained_operand_scale_bytes_int16": 2 * selected * exponents.shape[1] * exponents.shape[2],
        "K": weights.block, "N": 128,
        "scope": "encoded arithmetic and conditional issue ledger; no target timing or energy",
    }
