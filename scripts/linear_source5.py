"""Strong direct five-bit control with current-range, containing FP32 steps.

No activation calibration or learned clipping. This standard quantizer separates
granularity/format effects from restrictions to binary scales. Layout counts
are proposed LOW4/extension inventories, not emitted packets or physical traffic.
"""

import numpy as np

from linear_pair_storage import linear_steps
from lowbit_extension import Encoding


def encode(values, *, outputs, policy):
    x = np.asarray(values)
    if (
        x.dtype != np.float32
        or x.ndim != 2
        or min(x.shape) < 1
        or not np.isfinite(x).all()
        or type(outputs) is not int
        or outputs < 1
        or policy != "linear5"
    ):
        raise ValueError("finite FP32 rows, output width and linear5 required")
    rows, width = x.shape
    cells = np.pad(x, ((0, 0), (0, (-width) % 256))).reshape(rows, -1, 256)
    maximum = np.max(np.abs(cells), axis=-1)
    step = linear_steps(maximum, 15)
    codes = np.rint(cells / step[..., None]).astype(np.int8)
    if np.any(np.abs(codes.astype(np.int16)) > 15):
        raise ArithmeticError("containing linear5 grid exceeded its integer range")
    active = maximum > 0
    layout_bytes = direct_bytes = positions = 0
    for g in range(cells.shape[1]):
        k = min(256, width - 256 * g)
        degree = np.count_nonzero(
            (codes[:, g, :k] < -8) | (codes[:, g, :k] > 7), axis=-1
        )
        layout_bytes += rows * ((4 * k + 7) // 8 + 5) + int(
            np.minimum(degree, (k + 7) // 8).sum()
        )
        direct_bytes += rows * ((5 * k + 7) // 8 + 4)
        positions += int(degree.sum())
    counts = dict(
        source_values=x.size,
        range_values=x.size,
        source_groups=active.size,
        active_groups=int(active.sum()),
        fine_groups=int(active.sum()),
        fine_encoder_values=x.size,
        coarse_encoder_values=0,
        total_encoder_values=x.size,
        reference_padded_encoder_values=cells.size,
        source_fp32_steps=active.size,
        source_fp32_normalization_values=x.size,
        source_step_output_multiplies=active.size * outputs,
        declared_padded_source_step_multiplies=active.size
        * ((outputs + 127) // 128 * 128),
        virtual_sign_positions=positions,
        virtual_sign_product_opportunities=positions * outputs,
        proposed_source_layout_bytes=layout_bytes,
        uniform_direct_source_layout_bytes=direct_bytes,
    )
    return Encoding(codes, np.zeros(active.shape, np.int16), active, counts, steps=step)
