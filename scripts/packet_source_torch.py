"""CPU source-retention oracle with separate range and precision granularities.

Each128-value packet owns one fine8 scale and four32-value precision cells.
Full uint32 observations are retained for audit, rather than presented as a
deployed packed observer. Receiving matrix precision is a separate choice.
"""

import numpy as np
import torch

from integer_packet_budget import observe, select
from linear_pair_storage import linear_steps
from source_storage_counts import fine8_counts


def transform(values, *, tolerance_bits=3, allocation="pooled"):
    if values.device.type != "cpu" or values.dtype != torch.float32 or values.ndim < 2:
        raise ValueError("CPU FP32 source tensors are required")
    source = values.detach().numpy().reshape(-1, values.shape[-1])
    if source.shape[1] % 128 or not np.isfinite(source).all():
        raise ValueError("finite whole128-value source packets are required")
    rows, width = source.shape
    planes = width // 128
    packets = source.reshape(rows, planes, 128)
    steps = linear_steps(np.abs(packets).max(-1), 127)
    fine = np.rint(packets / steps[..., None]).astype(np.int8)
    statistics = observe(fine)
    choices = select(statistics, tolerance_bits=tolerance_bits, allocation=allocation)
    modes = (choices["mode_byte"][:, None] >> (2 * np.arange(4))) & 3
    widths = np.take(np.array([4, 6, 8], dtype=np.uint8), modes)
    codes = fine.reshape(-1, 4, 32)
    step = steps.reshape(-1, 1, 1)
    baseline = codes.astype(np.float32) * step
    changed = baseline.copy()
    for bits in (4, 6):
        stride = 1 << (8 - bits)
        candidate = np.clip(
            np.rint(codes.astype(np.float64) / stride),
            -(1 << (bits - 1)),
            (1 << (bits - 1)) - 1,
        ).astype(np.int8)
        changed = np.where(
            widths[..., None] == bits,
            candidate.astype(np.float32) * np.ldexp(step, 8 - bits),
            changed,
        )
    if not np.isfinite(baseline).all() or not np.isfinite(changed).all():
        raise ValueError("finite reconstructed FP32 packet values are required")
    delta = changed.astype(np.float64) - baseline.astype(np.float64)
    squared = np.square(delta).sum((1, 2))
    norm = np.square(baseline.astype(np.float64)).sum((1, 2))
    ratio = np.divide(squared, norm, out=np.zeros_like(squared), where=norm > 0)
    source_values = source.size
    total_squared, total_delta = float(squared.sum()), float(delta.sum())
    record = {
        "schema": "shared-scale-packet-v1",
        "packet_allocation": allocation,
        "packet_tolerance_bits": tolerance_bits,
        "rows": rows,
        "K": width,
        "group_size": 128,
        "groups": rows * planes,
        "precision_group_size": 32,
        "precision_cells": rows * planes * 4,
        "source_values": source_values,
        "coarse_groups": int((widths < 8).sum()),
        "prune_groups": 0,
        "coarse_logical_reduction_values": int((widths < 8).sum()) * 32,
        "selected_width_groups": {str(b): int((widths == b).sum()) for b in (4, 6, 8)},
        "selected_width_values": {
            str(b): int((widths == b).sum()) * 32 for b in (4, 6, 8)
        },
        "fine_zero_values": int((baseline == 0).sum()),
        "selected_zero_values": int((changed == 0).sum()),
        "summary_array_bytes": statistics.nbytes,
        "counted_observer_field_bits_per_packet": 164,
        "maximum_increment_relative_to_fine_after_fp32_store": float(
            np.sqrt(ratio.max())
        ),
        "fp64_diagnostic_poststore_budget_violations": int(
            (ratio > 2.0 ** (-2 * tolerance_bits)).sum()
        ),
        "increment_signed_mean_vs_fine8": total_delta / source_values,
        "increment_rms_vs_fine8": float(np.sqrt(total_squared / source_values)),
        "constant_direction_error_fraction": (
            total_delta**2 / (source_values * total_squared) if total_squared else 0
        ),
        "lossless_fine8_counts": fine8_counts(fine, width),
    }
    arrays = {
        "packet_statistics": statistics.reshape(rows, planes, 4, 3),
        "packet_modes": choices["mode_byte"].reshape(rows, planes),
    }
    return torch.from_numpy(changed.reshape(values.shape).copy()), record, arrays
