"""Adapt causal producer-panel queries to the existing early-GRN numerical path.

Original statistics remain the caller's responsibility. The whole-model adapter
checks semantics; actual lane service and source live sets have separate ledgers.
It does not claim that framework norm evaluation itself is a streaming circuit.
"""

import numpy as np
import torch

from grn_gain_placement import Source
from producer_range_join import join_panels


def source(values, case):
    if (
        case != "raw8"
        or values.dtype != np.float32
        or values.ndim != 4
        or len(values) != 1
        or min(values.shape) < 1
        or values.shape[-1] % 128
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "finite batch-one FP32 NHWC raw8 source with complete producer128 cells required"
        )
    rows = torch.from_numpy(values.reshape(-1, values.shape[-1]))
    m, c = rows.shape
    groups = list(
        join_panels(
            (rows[:, i : i + 128] for i in range(0, c, 128)), rows=m, channels=c
        )
    )
    codes = np.stack([g.codes.numpy() for g in groups], axis=1)
    exponents = np.concatenate([g.exponents.numpy() for g in groups], axis=-1).astype(
        np.int16
    )
    return Source(codes, exponents, np.full(m, 8, np.uint8), tuple(values.shape), False)
