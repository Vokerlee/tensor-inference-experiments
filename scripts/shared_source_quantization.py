"""Quantize a block input before its internal readers split into branches."""

from contextlib import contextmanager

import torch
import torch.nn.functional as functional

from winograd_input_encoding import scale_exponents


def quantize_source(source: torch.Tensor, *, bits: int = 8, group: int = 32):
    """POT symmetric quantization per original pixel/channel group.

    Reconstructed values feed every reader inside the hooked block. Physical
    code storage is not implemented by a floating Tensor replacement.
    """
    if (source.ndim != 4 or min(source.shape) < 1 or not source.is_floating_point()
            or bits not in (4, 8) or group != 32 or not torch.isfinite(source).all()):
        raise ValueError("finite NCHW source, G32 and symmetric INT4/8 required")
    channels = source.shape[1]
    values = source.float().permute(0, 2, 3, 1).contiguous()
    padded = functional.pad(values, (0, (-channels) % group))
    grouped = padded.reshape(*padded.shape[:-1], -1, group)
    maximum = grouped.abs().amax(-1)
    exponents = scale_exponents(maximum, bits)
    scale = torch.ldexp(torch.ones_like(maximum), exponents)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("scale outside finite FP32 domain")
    limit = (1 << (bits - 1)) - 1
    codes = (grouped / scale[..., None]).round().clamp(-limit, limit).to(torch.int8)
    restored = torch.ldexp(codes.float(), exponents[..., None]).reshape(padded.shape)
    result = restored[..., :channels].permute(0, 3, 1, 2).contiguous().to(source.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("reconstructed source outside finite consumer dtype")
    difference = result.float() - source.float()
    return result, {
        "source_bits": bits, "source_group": group, "input_shape": list(source.shape),
        "source_values": source.numel(), "padded_values": padded.numel(),
        "observer_groups": exponents.numel(),
        "zero_groups": int((maximum == 0).sum()),
        "logical_packed_code_bytes": (padded.numel() * bits + 7) // 8,
        "scale_bytes_assuming_int16": 2 * exponents.numel(),
        "bf16_source_bytes": 2 * source.numel(),
        "source_changed_values": int(result.ne(source).sum()),
        "maximum_source_error": float(difference.abs().max()),
        "source_error_squared_sum": float(difference.double().square().sum()),
        "error_statistics_are_evaluation_only": True,
        "scope": "all internal readers receive one reconstructed block input",
    }


@contextmanager
def changed_inputs(blocks: dict, records: list, *, bits: int = 8, quantizer=None):
    """Restore only our hooks, including after an exception in any reader."""
    handles = []

    def replacement(name):
        def hook(module, inputs):
            if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
                raise ValueError("one positional Tensor block input required")
            result, stats = (quantize_source(inputs[0], bits=bits) if quantizer is None
                             else quantizer(inputs[0]))
            records.append({"layer": name, **stats})
            return (result,)
        return hook

    try:
        for name, block in blocks.items():
            handles.append(block.register_forward_pre_hook(replacement(name)))
        yield
    finally:
        for handle in handles:
            handle.remove()
