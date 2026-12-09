"""Current-group activation quantization for diagnostic matched-input probes.

Weights and matrix arithmetic are unchanged. This emulates input reconstruction,
not an integer accumulator, native low-bit kernel or accelerator timing.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as functional


def quantize_groups(value, bits, group_size=32, axis=-1):
    """Symmetric current-amax/RNE codes, FP32 scaling, original-dtype output.

    Partial groups are padded with zero only for reduction. The padding never
    becomes part of the output. Return a reconstructed tensor and scalar stats.
    """
    if bits not in (4, 8) or group_size < 1:
        raise ValueError("diagnostic quantization supports bits4/8 and positive groups")
    if value.dtype not in (torch.float16, torch.bfloat16, torch.float32) or not value.numel() or value.ndim < 1:
        raise ValueError("nonempty FP16/BF16/FP32 activation required")
    if not -value.ndim <= axis < value.ndim:
        raise ValueError("activation axis outside tensor dimensions")
    if not torch.isfinite(value).all():
        raise ValueError("finite activation required")
    axis %= value.ndim
    moved = value.movedim(axis, -1)
    channels = moved.shape[-1]
    padding = (-channels) % group_size
    source = moved.float().reshape(-1, channels)
    grouped = functional.pad(source, (0, padding)).reshape(source.shape[0], -1, group_size)
    maximum = grouped.abs().amax(dim=-1, keepdim=True)
    limit = (1 << (bits - 1)) - 1
    scale = torch.where(maximum > 0, maximum / limit, torch.ones_like(maximum))
    if not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("FP32 scale underflow/overflow is outside this diagnostic domain")
    codes = torch.round(grouped / scale).clamp(-limit, limit)
    reconstructed = (codes * scale).reshape(source.shape[0], -1)[:, :channels]
    restored = reconstructed.reshape(moved.shape).movedim(-1, axis).to(value.dtype)
    output = torch.empty_like(value, memory_format=torch.preserve_format)
    output.copy_(restored)
    if any(size > 1 and before != after for size, before, after in
           zip(value.shape, value.stride(), output.stride(), strict=True)):
        raise ValueError("diagnostic reconstruction would change a meaningful input stride")
    error = output.float() - value.float()
    energy = value.double().square().mean().item()
    mse = error.double().square().mean().item()
    statistics = dict(
        bits=bits, group_size=group_size, axis=axis, elements=value.numel(),
        groups=maximum.numel(), group_padding=padding, shape=list(value.shape),
        stride=list(value.stride()), dtype=str(value.dtype),
        maximum_abs=value.float().abs().max().item(),
        group_amax_minimum=maximum.min().item(), group_amax_mean=maximum.mean().item(),
        group_amax_maximum=maximum.max().item(), zero_groups=int((maximum == 0).sum().item()),
        zero_reconstruction=int((output == 0).sum().item()),
        input_zero_count=int((value == 0).sum().item()), mse=mse,
        relative_mse=mse / energy if energy else None,
        maximum_absolute_error=error.abs().max().item(),
    )
    return output, statistics


@dataclass
class ActivationMode:
    bits: int | None = None
    group_size: int = 32
    records: list = field(default_factory=list)
    label: str = "high"


@contextmanager
def activation_modes(model, mode):
    """Quantize only Linear and dense1x1 Conv2d inputs; always restore hooks."""
    handles = []
    selected = []

    def make_hook(name, axis):
        def hook(layer, args, kwargs):
            if mode.bits is None:
                return None
            value = args[0] if args else kwargs["input"]
            output, statistics = quantize_groups(value, mode.bits, mode.group_size, axis)
            mode.records.append(dict(label=mode.label, module=name, **statistics))
            if args:
                return (output, *args[1:]), kwargs
            return args, dict(kwargs, input=output)

        return hook

    try:
        for name, layer in model.named_modules():
            if isinstance(layer, nn.Linear):
                axis = -1
            elif isinstance(layer, nn.Conv2d) and layer.kernel_size == (1, 1) and layer.groups == 1:
                axis = 1
            else:
                continue
            handles.append(layer.register_forward_pre_hook(make_hook(name, axis), with_kwargs=True))
            selected.append(name)
        yield selected
    finally:
        for handle in handles:
            handle.remove()
