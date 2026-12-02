"""Deterministic complete-region samples of already executed Conv3d calls.

Inputs are the actual arguments received by the inner convolution. Any temporal
padding or state handling performed by its parent is therefore already present.
This helper neither invents context nor changes the executed convolution.
"""

from math import prod

import numpy as np
import torch
import torch.nn.functional as functional


def _positions(count, samples):
    selected = min(count, samples)
    if selected == 1:
        return [0]
    result = []
    for index in range(selected):
        quotient, remainder = divmod(index * (count - 1), selected - 1)
        half = 2 * remainder - (selected - 1)
        result.append(quotient + int(half > 0 or (half == 0 and quotient % 2)))
    return result


def _array(value):
    return value.detach().float().cpu().numpy()


def sample(layer, values, output, *, samples=8, tile=(2, 4, 4), include_weights=True):
    """Return geometry and bounded FP32 views of actual source/output regions.

    Sampling uses evenly spaced linear region indices with exact integer
    nearest-even rounding. Only dense stride-one/dilation-one 3x3x3 with numeric
    zero padding is sampled. Other calls retain geometry/MACs and an exclusion.
    Weights may be omitted when a separate hash-bound parent owns those bytes.
    """
    if (
        not isinstance(layer, torch.nn.Conv3d)
        or type(samples) is not int
        or samples < 1
        or not isinstance(tile, tuple)
        or len(tile) != 3
        or any(type(size) is not int or size < 1 for size in tile)
        or type(include_weights) is not bool
        or not isinstance(values, torch.Tensor)
        or not isinstance(output, torch.Tensor)
        or values.ndim != 5
        or output.ndim != 5
        or min(values.shape) < 1
        or min(output.shape) < 1
        or values.shape[0] != output.shape[0]
        or values.shape[1] != layer.in_channels
        or output.shape[1] != layer.out_channels
        or values.device != output.device
        or any(
            value.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            for value in (values, output, layer.weight)
        )
    ):
        raise ValueError(
            "matching nonempty Conv3d arguments/output and valid sample/tile settings required"
        )
    numeric_padding = isinstance(layer.padding, tuple) and len(layer.padding) == 3
    eligible = (
        layer.kernel_size == (3, 3, 3)
        and layer.stride == (1, 1, 1)
        and layer.dilation == (1, 1, 1)
        and layer.groups == 1
        and layer.padding_mode == "zeros"
        and numeric_padding
    )
    row = dict(
        input_shape=list(values.shape),
        output_shape=list(output.shape),
        kernel=list(layer.kernel_size),
        stride=list(layer.stride),
        dilation=list(layer.dilation),
        groups=layer.groups,
        module_padding=list(layer.padding) if numeric_padding else layer.padding,
        padding_mode=layer.padding_mode,
        source_dtype=str(values.dtype),
        output_dtype=str(output.dtype),
        weight_dtype=str(layer.weight.dtype),
        macs=output.numel()
        * (layer.in_channels // layer.groups)
        * prod(layer.kernel_size),
        eligible=eligible,
        samples=0,
        sampling="integer-rational linspace, nearest-even",
        tile=list(tile),
        bias_present=layer.bias is not None,
    )
    if not eligible:
        row["exclusion"] = (
            "requires dense numeric-zero-padded stride-one/dilation-one 3x3x3"
        )
        return row, {}
    pt, ph, pw = layer.padding
    source = functional.pad(values, (pw, pw, ph, ph, pt, pt))
    if tuple(source.shape[2:]) != tuple(size + 2 for size in output.shape[2:]):
        raise ValueError("recorded output shape disagrees with dense 3x3x3 geometry")
    grid = (
        output.shape[0],
        *(size // step for size, step in zip(output.shape[2:], tile)),
    )
    row.update(
        complete_regions=prod(grid),
        unpaired_frames=output.shape[2] % tile[0],
        spatial_tail=[output.shape[i + 3] % tile[i + 1] for i in range(2)],
        padded_source_shape=list(source.shape),
    )
    if not prod(grid):
        return row, {}
    patches, references, positions = [], [], []
    for index in _positions(prod(grid), samples):
        b, t, y, x = map(int, np.unravel_index(index, grid))
        t, y, x = (coordinate * step for coordinate, step in zip((t, y, x), tile))
        patches.append(
            _array(
                source[
                    b, :, t : t + tile[0] + 2, y : y + tile[1] + 2, x : x + tile[2] + 2
                ]
            )
        )
        references.append(
            _array(output[b, :, t : t + tile[0], y : y + tile[1], x : x + tile[2]])
        )
        positions.append([b, t, y, x])
    row["samples"] = len(positions)
    arrays = dict(
        patches=np.stack(patches),
        native_regions=np.stack(references),
        positions=np.array(positions, np.int64),
        bias=(
            np.zeros(layer.out_channels, np.float32)
            if layer.bias is None
            else _array(layer.bias)
        ),
    )
    if include_weights:
        arrays["weight"] = _array(layer.weight)
    return row, arrays


def same_bits(first, second):
    """Compare strided tensor bytes, including zero signs and NaN payloads."""
    if (
        not isinstance(first, torch.Tensor)
        or not isinstance(second, torch.Tensor)
        or first.shape != second.shape
        or first.dtype != second.dtype
        or first.device != second.device
    ):
        return False
    return torch.equal(
        first.detach().contiguous().reshape(-1).view(torch.uint8),
        second.detach().contiguous().reshape(-1).view(torch.uint8),
    )
