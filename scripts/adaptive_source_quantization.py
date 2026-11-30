"""Live source-L1 INT4/INT8 gate, without receiving matrix products.

This is a numerical comparison baseline, not a new mixed-precision claim.
It constrains source reconstruction error, not network output error.
"""

import torch
import torch.nn.functional as functional

from winograd_input_encoding import scale_exponents


def quantize_source(source: torch.Tensor, *, threshold_shift: int = 4, return_arrays: bool = False):
    """Use INT4 iff 2**threshold_shift * sum(abs(x-q4)) <= sum(abs(x)).

    Groups are 32 channels of one original pixel, before any replication.
    A hardware implementation can re-encode rejected groups as INT8. This
    vectorized reference computes both candidates and reports that separately.
    One fixed global shift is an explicit policy knob, not learned calibration.
    """
    if (source.ndim != 4 or min(source.shape) < 1 or not source.is_floating_point()
            or not torch.isfinite(source).all() or type(threshold_shift) is not int
            or not 1 <= threshold_shift <= 8):
        raise ValueError("finite NCHW source and integer threshold shift1..8 required")
    channels = source.shape[1]
    values = source.float().permute(0, 2, 3, 1).contiguous()
    padded = functional.pad(values, (0, (-channels) % 32))
    grouped = padded.reshape(*padded.shape[:-1], -1, 32)
    maximum = grouped.abs().amax(-1)

    def candidate(bits):
        exponent = scale_exponents(maximum, bits)
        scale = torch.ldexp(torch.ones_like(maximum), exponent)
        if not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("candidate scale outside finite FP32 domain")
        limit = (1 << (bits - 1)) - 1
        codes = (grouped / scale[..., None]).round().clamp(-limit, limit).to(torch.int8)
        reconstructed = torch.ldexp(codes.float(), exponent[..., None])
        return codes, exponent, reconstructed

    low, low_exponent, low_values = candidate(4)
    signal = grouped.abs().sum(-1)
    low_error = (grouped - low_values).abs().sum(-1)
    scaled_error = torch.ldexp(low_error, torch.full_like(low_exponent, threshold_shift))
    if not torch.isfinite(signal).all() or not torch.isfinite(scaled_error).all():
        raise ValueError("source-L1 gate outside finite FP32 domain")
    selected = scaled_error <= signal
    high, high_exponent, _ = candidate(8)
    codes = torch.where(selected[..., None], low, high)
    exponents = torch.where(selected, low_exponent, high_exponent)
    reconstructed = torch.ldexp(codes.float(), exponents[..., None]).reshape(padded.shape)
    result = reconstructed[..., :channels].permute(0, 3, 1, 2).contiguous().to(source.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("reconstructed source outside finite consumer dtype")
    groups = selected.numel()
    low_groups = int(selected.sum())
    high_groups = groups - low_groups
    difference = result.float() - source.float()
    stats = {
        "policy": "source-l1-4-or-8", "threshold_shift": threshold_shift,
        "source_group": 32, "input_shape": list(source.shape),
        "source_values": source.numel(), "padded_values": padded.numel(),
        "observer_groups": groups, "zero_groups": int((maximum == 0).sum()),
        "int4_groups": low_groups, "int8_groups": high_groups,
        "logical_packed_code_bytes": 16 * low_groups + 32 * high_groups,
        "scale_bytes_assuming_int16": 2 * groups,
        "mode_bitmap_bytes": (groups + 7) // 8,
        "bf16_source_bytes": 2 * source.numel(),
        "candidate_int4_values": padded.numel(),
        "conditional_int8_reencode_values": 32 * high_groups,
        "reference_computes_both_candidates_values": 2 * padded.numel(),
        "raw_group_retention_bytes_bf16": 64,
        "source_changed_values": int(result.ne(source).sum()),
        "maximum_source_error": float(difference.abs().max()),
        "source_error_squared_sum": float(difference.double().square().sum()),
        "error_statistics_are_evaluation_only": True,
        "scope": "all internal readers receive one reconstructed block input",
        "gate_scope": "relative source-L1; no output, task or floating-arithmetic certificate",
    }
    if return_arrays:
        arrays = {"source": source.float(), "codes": codes, "exponents": exponents,
                  "int4": selected, "source_l1": signal, "low_error_l1": low_error,
                  "reconstructed": result.float()}
        return result, stats, arrays
    return result, stats
