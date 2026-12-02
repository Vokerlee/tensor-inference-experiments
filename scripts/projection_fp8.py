"""Contained E4M3/POT projection operands, reconstructed for BF16 controls.

This is a numerical baseline, not a native FP8 kernel. Weight preparation uses
only checkpoint values. Activation scales use only the current source group.
K256 grouping is a target-matched control, not NVIDIA's K128 blockwise recipe.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional


@dataclass(frozen=True)
class UniformGeometry:
    reduction_size: int
    output_size: int
    group_size: int = 256
    panel_width: int = 128


def quantize(groups):
    """One containing POT scale for each final-axis group; RTNE E4M3 codes."""
    if groups.ndim < 2 or min(groups.shape) < 1 or not torch.isfinite(groups).all():
        raise ValueError("nonempty finite FP8 groups required")
    maximum = groups.float().abs().amax(-1)
    fraction, exponent = torch.frexp(maximum.double() / 448)
    exponent = exponent - (fraction == 0.5).int()
    scale = torch.where(
        maximum > 0, torch.ldexp(torch.ones_like(fraction), exponent), 1
    ).float()
    if (
        not torch.isfinite(scale).all()
        or (scale < torch.finfo(torch.float32).tiny).any()
        or (scale.double() * 448 < maximum.double()).any()
    ):
        raise ValueError("FP8 scale outside finite normal FP32 containment domain")
    codes = (groups.float() / scale[..., None]).to(torch.float8_e4m3fn)
    restored = codes.float() * scale[..., None]
    storage = restored.bfloat16()
    if not torch.isfinite(storage).all() or not torch.equal(storage.float(), restored):
        raise ValueError(
            "FP8/POT operands are not exactly representable in BF16 storage"
        )
    return storage, scale, maximum > 0


def encode_source(source, *, group=256):
    if (
        source.ndim != 2
        or not isinstance(group, int)
        or isinstance(group, bool)
        or group < 1
    ):
        raise ValueError("source[M,K] and positive group required")
    padded = functional.pad(source.float(), (0, (-source.shape[1]) % group))
    values, scale, active = quantize(padded.reshape(len(source), -1, group))
    return values.flatten(1)[:, : source.shape[1]], scale, active


def prepare_weight(weight, *, group=256, panel=128):
    """Prepare [N,K] checkpoint weights with one scale per [Npanel,Kgroup]."""
    if (
        weight.ndim != 2
        or not isinstance(group, int)
        or isinstance(group, bool)
        or group < 1
        or not isinstance(panel, int)
        or isinstance(panel, bool)
        or panel < 1
    ):
        raise ValueError("weight[N,K] and positive grouping required")
    n, k = weight.shape
    padded = functional.pad(weight.float(), (0, (-k) % group, 0, (-n) % panel))
    tiles = padded.reshape(-1, panel, padded.shape[1] // group, group).permute(
        0, 2, 1, 3
    )
    encoded, scale, active = quantize(tiles.flatten(2))
    restored = encoded.reshape(*tiles.shape).permute(0, 2, 1, 3).reshape(padded.shape)
    return restored[:n, :k].contiguous(), scale, active
