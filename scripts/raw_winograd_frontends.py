"""Strong raw-BF16 F2 frontend controls; no new transform or quantizer claim.

Original source values remain unchanged. BF16 intermediate rounding and fixed
add-graph rematerialization are separate controls. Tiny constant transforms in
the historical reference do not propose an extra receiving GEMM in hardware.
Logical buffer widths/add counts are not measured timing, traffic or energy.
"""

from dataclasses import dataclass

import numpy as np
import torch

from winograd_error_observer import subtile_inputs
from winograd_input_encoding import _axis
from winograd_precision_control import Encoding, encode


MODES = (
    "legacy",
    "fp32-vertical",
    "fp32-horizontal",
    "bf16-vertical",
    "bf16-horizontal",
    "bf16-both",
    "fp32-direct",
)
TERMS = (((0, 1), (2, -1)), ((1, 1), (2, 1)), ((2, 1), (1, -1)), ((1, 1), (3, -1)))


@dataclass(frozen=True)
class Frontend:
    values: np.ndarray
    statistics: dict


def _round_bf16(values):
    result = values.bfloat16().float()
    if not torch.isfinite(result).all():
        raise ValueError("BF16 intermediate overflow is outside this control")
    return result, int(torch.count_nonzero(result != values))


def transform(patches, mode):
    if (
        mode not in MODES
        or patches.dtype != np.float32
        or patches.ndim != 4
        or patches.shape[-2:] != (6, 6)
        or min(patches.shape) < 1
        or not np.isfinite(patches).all()
        or np.any(patches.view(np.uint32) & np.uint32(65535))
    ):
        raise ValueError("finite BF16-exact FP32 R,C,6,6 raw source required")
    source = torch.from_numpy(patches)
    x = torch.cat(
        [source[:, :, y : y + 4, z : z + 4] for y in (0, 2) for z in (0, 2)], dim=0
    )
    first_changes = last_changes = 0
    if mode == "legacy":
        values = subtile_inputs(source, 2).numpy()
    elif mode == "fp32-direct":
        output = torch.empty_like(x)
        for i, row in enumerate(TERMS):
            for j, column in enumerate(TERMS):
                # Two horizontal pairs, then the vertical pair: three fixed
                # add/sub operations, with no first-stage plane retention.
                (r0, rs0), (r1, rs1) = row
                (c0, cs0), (c1, cs1) = column
                a = cs0 * x[:, :, r0, c0] + cs1 * x[:, :, r0, c1]
                b = cs0 * x[:, :, r1, c0] + cs1 * x[:, :, r1, c1]
                output[:, :, i, j] = rs0 * a + rs1 * b
        values = output.permute(2, 3, 0, 1).flatten(0, 1).contiguous().numpy()
    else:
        horizontal = mode.endswith("horizontal")
        oriented = x if horizontal else x.transpose(-1, -2)
        first = _axis(oriented, 2)
        if mode.startswith("bf16"):
            first, first_changes = _round_bf16(first)
        output = _axis(first.transpose(-1, -2), 2)
        if horizontal:
            output = output.transpose(-1, -2)
        if mode == "bf16-both":
            output, last_changes = _round_bf16(output)
        values = output.permute(2, 3, 0, 1).flatten(0, 1).contiguous().numpy()
    if not np.isfinite(values).all():
        raise ValueError("nonfinite FP32 transform outside this control")
    return Frontend(
        values,
        dict(
            mode=mode,
            windows=4 * len(patches),
            channels=patches.shape[1],
            logical_source_transform_scalar_additions=(
                48 if mode == "fp32-direct" else 32
            )
            * 4
            * len(patches)
            * patches.shape[1],
            first_stage_bytes_per_value=(
                0 if mode == "fp32-direct" else 2 if mode.startswith("bf16") else 4
            ),
            coordinate_bytes_per_value=2 if mode == "bf16-both" else 4,
            first_stage_bf16_changed_values=first_changes,
            final_stage_bf16_changed_values=last_changes,
            source_values_changed=0,
        ),
    )


def encode_source(values, *, reciprocal=False):
    """Use identical containing steps; compare division with one RC and mul.

    The historical helper also computes division codes as OFFLINE reference.
    A deployed RC path needs a range step, one FP32 reciprocal per row, then
    one FP32 multiply/RNE per value. No reference product selects a mode.
    """
    reference = encode(values, 8)
    if not reciprocal:
        return reference, 0
    inverse = np.float32(1) / reference.steps
    if not np.isfinite(inverse).all() or np.any(inverse < np.finfo(np.float32).tiny):
        raise ValueError("normal finite reciprocal required by this control")
    codes = np.rint(values * inverse[..., None]).astype(np.int32)
    assert np.abs(codes).max() <= 127
    return Encoding(codes, reference.steps), int(
        np.count_nonzero(codes != reference.codes)
    )
