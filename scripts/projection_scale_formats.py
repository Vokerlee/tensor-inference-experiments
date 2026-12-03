"""Existing INT8 scale formats as source-only projection controls.

Current groups use the established contained POT, dyadic3 or linear scale
reference. Reconstruction includes FP32 multiplication and the source's final
storage cast. This is not a packed receiver or target reciprocal implementation.
The integer zero code reconstructs positive zero; a floating RNE reference may
retain negative zero, which a receiving-arithmetic control must distinguish.
"""

import torch
import torch.nn.functional as functional

from block_scale_formats import encode


def encode_source(source, *, format="linear", group=256, return_codes=False):
    if (
        source.ndim != 2
        or min(source.shape) < 1
        or source.dtype not in (torch.float32, torch.bfloat16)
        or not isinstance(group, int)
        or isinstance(group, bool)
        or group < 1
    ):
        raise ValueError(
            "nonempty BF16/FP32 source rows and positive grouping required"
        )
    padded = functional.pad(source.float(), (0, (-source.shape[1]) % group))
    groups = padded.reshape(len(source), -1, group)
    codes, scale = encode(groups, format)
    restored = (
        (codes.float() * scale[..., None])
        .flatten(1)[:, : source.shape[1]]
        .to(source.dtype)
    )
    if not torch.isfinite(restored).all():
        raise ValueError("INT8 reconstruction outside the source storage domain")
    result = restored, scale, groups.abs().amax(-1) > 0
    return (*result, codes) if return_codes else result
