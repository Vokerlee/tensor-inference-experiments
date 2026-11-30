"""Known Winograd algebra specialized to nearest2 followed by dense 3x3.

This materialized mathematical oracle uses nine planes from original source
pixels. It establishes no integer-format quality, streaming schedule or energy.
"""

from math import ceil

import torch
import torch.nn.functional as functional

from winograd_reference import restore_tiles


def _axis(values: torch.Tensor, operation: str, dimension: int) -> torch.Tensor:
    a, b, c = values.unbind(dimension)
    if operation == "input":
        parts = (a - b, b, b - c)
    elif operation == "weight":
        parts = (a, a + b + c, c)
    elif operation == "output":
        parts = (a + b, b - c)
    else:
        raise ValueError("input, weight or output transform required")
    return torch.stack(parts, dim=dimension)


def convolution(source: torch.Tensor, weight: torch.Tensor, bias=None,
                *, dtype=torch.float64) -> torch.Tensor:
    """Produce 2H by 2W output without forming the replicated source tensor.

    For one axis [a,b,b,c], multiply (a-b,b,b-c) by
    (g0,g0+g1+g2,g2), then return (p0+p1,p1-p2). Two-axis nesting
    gives nine matrix planes. Fixed transforms use scalar additions only.
    """
    if (source.ndim != 4 or weight.ndim != 4 or source.shape[1] != weight.shape[1]
            or min(source.shape) < 1 or min(weight.shape) < 1 or weight.shape[-2:] != (3, 3)
            or source.device != weight.device or dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(source).all() or not torch.isfinite(weight).all()):
        raise ValueError("compatible finite NCHW source, dense 3x3 weights and FP32/64 required")
    batch, channels, height, width = source.shape
    values = functional.pad(source.to(dtype), (1, 1, 1, 1))
    windows = values.unfold(2, 3, 1).unfold(3, 3, 1)
    windows = windows.permute(0, 2, 3, 1, 4, 5).reshape(-1, channels, 3, 3)
    transformed = _axis(_axis(windows, "input", -2), "input", -1)
    transformed = transformed.permute(2, 3, 0, 1).flatten(0, 1).contiguous()
    prepared = _axis(_axis(weight.to(dtype), "weight", -2), "weight", -1)
    prepared = prepared.permute(2, 3, 1, 0).flatten(0, 1).contiguous()
    products = torch.bmm(transformed, prepared)
    products = products.reshape(3, 3, -1, weight.shape[0]).permute(2, 3, 0, 1)
    output = _axis(_axis(products, "output", -2), "output", -1)
    shape = (batch, 2 * height, 2 * width, height, width)
    result = restore_tiles(output, shape, 2)
    if bias is not None:
        if bias.shape != (weight.shape[0],) or not torch.isfinite(bias).all():
            raise ValueError("one finite bias per output channel required")
        result = result + bias.to(dtype)[None, :, None, None]
    return result


def issue_counts(channels: int, outputs: int, positions: int, block: int) -> dict:
    """Conditional K/N issue counts for the same four high-resolution phases.

    Phase folding uses FOUR shifted 2x2 kernels, with phase-dependent patches.
    N tails cannot be packed across phases for free. No quantization/scale or
    program/retention cost is inferred from this shape ledger.
    """
    if min(channels, outputs, positions) < 1 or block not in (128, 256):
        raise ValueError("positive C/O/M and physical K128/256 required")
    windows = ceil(outputs / 128)
    return {"C": channels, "O": outputs, "M_original": positions, "K": block, "N": 128,
            "phase_folded_vectors": 4 * positions * ceil(4 * channels / block) * windows,
            "support_f2_vectors": 9 * positions * ceil(channels / block) * windows,
            "dense_f2_vectors": 16 * positions * ceil(channels / block) * windows,
            "f2_with_structural_plane_elision_vectors": 9 * positions * ceil(channels / block) * windows}
