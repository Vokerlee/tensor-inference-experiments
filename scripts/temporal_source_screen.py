"""Integer-only temporal representability and zero-aware conditional work."""

import torch
import torch.nn.functional as functional

from winograd_input_encoding import scale_exponents


def encode_source(values: torch.Tensor, bits: int, block: int = 256):
    return encode_source_candidates(values, (bits,), block)[bits]


def encode_source_candidates(values: torch.Tensor, widths, block: int = 256):
    """Share one raw maximum across requested source-precision candidates."""
    widths = tuple(dict.fromkeys(widths))
    if (values.ndim != 3 or values.shape[0] not in (3, 4) or min(values.shape) < 1
            or not widths or any(bits not in (6, 7, 8) for bits in widths) or block not in (128, 256)
            or not torch.isfinite(values).all()):
        raise ValueError("three/four finite [tap-plane,row,C] sources and INT6/7/8 K128/256 required")
    padded = functional.pad(values.float(), (0, (-values.shape[-1]) % block))
    grouped = padded.reshape(*padded.shape[:2], -1, block)
    maximum = grouped.abs().amax(-1)
    candidates = {}
    for bits in widths:
        exponents = scale_exponents(maximum, bits)
        scale = torch.ldexp(torch.ones_like(exponents, dtype=torch.float32), exponents)
        if not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("source scale outside finite positive FP32 range")
        limit = (1 << (bits - 1)) - 1
        codes = (grouped / scale[..., None]).round().clamp(-limit, limit).to(torch.int8)
        candidates[bits] = (codes.reshape(padded.shape), exponents)
    return candidates


def aligned_source(codes: torch.Tensor, exponents: torch.Tensor, block: int = 256):
    if (codes.dtype != torch.int8 or codes.ndim != 3 or codes.shape[0] != 4
            or min(codes.shape) < 1 or block not in (128, 256) or codes.shape[-1] % block
            or (codes == -128).any() or exponents.dtype != torch.int32
            or exponents.shape != (*codes.shape[:2], codes.shape[-1] // block)
            or exponents.device != codes.device or (exponents.abs() > 50).any()):
        raise ValueError("bounded symmetric codes and matching frame/row/K exponents required")
    grouped = codes.reshape(*codes.shape[:2], -1, block).long()
    active = grouped.ne(0).any(-1)
    anchor = torch.where(active, exponents, 1000).amin(0)
    anchor = torch.where(active.any(0), anchor, 0)
    shifts = torch.where(active, exponents - anchor[None], 0)
    aligned = grouped << shifts.clamp(0, 31)[..., None]
    a, b, c, d = aligned.unbind(0)
    transformed = torch.stack((a - c, b + c, c - b, b - d))
    eligible = ((shifts <= 31).all(0) & (aligned.abs().amax((0, 3)) <= 127)
                & (transformed.abs().amax((0, 3)) <= 127))
    active = active.int()
    direct = active[0] + 2 * active[1] + 2 * active[2] + active[3]
    fast = transformed.ne(0).any(-1).sum(0)
    return anchor, transformed, eligible, direct, fast


def inspect_source(codes: torch.Tensor, exponents: torch.Tensor, block: int = 256):
    _, _, eligible, direct, fast = aligned_source(codes, exponents, block)
    return eligible, direct, fast


def conditional_work(source_eligible, direct, fast, weight_eligible):
    """Ideal row/K/N choices; no free mode switches, compaction or energy claim."""
    if (source_eligible.ndim != 2 or direct.shape != source_eligible.shape
            or fast.shape != source_eligible.shape or weight_eligible.ndim != 2
            or weight_eligible.shape[0] != source_eligible.shape[1]):
        raise ValueError("row/K source masks and K/N prepared weight masks required")
    representable = source_eligible[..., None] & weight_eligible[None]
    selected = representable & (fast[..., None] < direct[..., None])
    baseline = direct[..., None].expand(selected.shape)
    work = torch.where(selected, fast[..., None], baseline)
    return {
        "sampled_row_k_n_groups": selected.numel(),
        "representable_row_k_n_groups": int(representable.sum()),
        "profitable_row_k_n_groups": int(selected.sum()),
        "zero_aware_direct_partial_vectors": int(baseline.sum()),
        "conditional_partial_vectors": int(work.sum()),
        "saved_partial_vectors": int((baseline - work).sum()),
    }
