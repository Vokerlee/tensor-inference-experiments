"""Reference execution of per-K bank-preserving affine output layouts.

A static weight-only map rearranges each physical K group independently.
Current source reductions choose the existing guarded arithmetic path. Each
FP32 group result scatters to original output columns before ordered cross-K
addition. These are software operations, not a measured hardware schedule.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional

from affine_temporal_execution import evaluate as evaluate_window
from affine_temporal_execution import prepare as prepare_window, prepare_source
from affine_weight_packing import window_eligibility


@dataclass(frozen=True)
class Window:
    columns: torch.Tensor
    valid: torch.Tensor
    weights: object


@dataclass(frozen=True)
class PackedWeights:
    groups: tuple
    outputs: int
    block: int
    descriptor_bytes: int


def prepare(codes, exponents, permutation, block=256):
    """Prepare immutable per-K coefficients and conditional result addresses."""
    if (
        codes.dtype != torch.int8
        or codes.ndim != 3
        or codes.shape[0] != 3
        or min(codes.shape) < 1
        or block not in (128, 256)
        or codes.shape[1] % block
        or (codes == -128).any()
        or exponents.dtype != torch.int32
        or exponents.shape != (codes.shape[1] // block, codes.shape[2])
        or exponents.device != codes.device
        or (exponents.abs() > 50).any()
    ):
        raise ValueError(
            "symmetric three-tap codes and matching physical K/scales required"
        )
    if permutation.shape[0] != codes.shape[1] // block or permutation.shape[2] != 128:
        raise ValueError("one N128 map per physical K group required")
    window_eligibility(np.ones(exponents.shape, dtype=bool), permutation)
    if not np.all(permutation % 128 == np.arange(128)):
        raise ValueError("conditional original-column output bank assignment changed")
    width = permutation.shape[1] * 128
    padded = functional.pad(codes, (0, width - codes.shape[2]))
    scales = functional.pad(exponents, (0, width - codes.shape[2]))
    groups = []
    for group, maps in enumerate(permutation):
        windows = []
        first = group * block
        for mapping in maps:
            columns = torch.as_tensor(mapping.astype(np.int64), device=codes.device)
            valid = columns < codes.shape[2]
            receiving = prepare_window(
                padded[:, first : first + block, columns],
                scales[group : group + 1, columns],
                block,
            )
            windows.append(Window(columns, valid, receiving))
        groups.append(tuple(windows))
    descriptor_bytes = permutation.size * (2 if width <= 65536 else 4)
    return PackedWeights(tuple(groups), codes.shape[2], block, descriptor_bytes)


def evaluate(codes, exponents, weights, *, force_direct=False, epilogue="int32"):
    """Scatter before cross-K addition; copy the first partial without +0."""
    if (
        codes.ndim != 3
        or codes.shape[0] != 4
        or codes.shape[2] != len(weights.groups) * weights.block
        or exponents.shape != (*codes.shape[:2], len(weights.groups))
    ):
        raise ValueError("four source planes and prepared K geometry required")
    total, stats = None, {
        "source_plan_row_k_groups": codes.shape[1] * len(weights.groups),
        "result_address_descriptor_bytes": weights.descriptor_bytes,
        "scattered_partial_values": 0,
        "cross_k_fp32_add_values": 0,
        "masked_dummy_output_values": 0,
    }
    for group, windows in enumerate(weights.groups):
        first = group * weights.block
        source = codes[:, :, first : first + weights.block]
        exponent = exponents[:, :, group : group + 1]
        plan = prepare_source(source, exponent, weights.block)
        partial = torch.empty(
            codes.shape[1], 2, weights.outputs, device=codes.device, dtype=torch.float32
        )
        for window in windows:
            value, counters = evaluate_window(
                source,
                exponent,
                window.weights,
                prepared_source=plan,
                force_direct=force_direct,
                epilogue=epilogue,
            )
            partial[:, :, window.columns[window.valid]] = value[:, :, window.valid]
            for key, count in counters.items():
                if isinstance(count, list):
                    count = sum(count)
                    key = key.removesuffix("_per_group") + "_k_n_groups"
                stats[key] = stats.get(key, 0) + count
            stats["scattered_partial_values"] += (
                partial.shape[0] * 2 * int(window.valid.sum())
            )
            stats["masked_dummy_output_values"] += (
                value.shape[0] * 2 * int((~window.valid).sum())
            )
        if total is None:
            total = partial
        else:
            total = total + partial
            stats["cross_k_fp32_add_values"] += partial.numel()
    return total, stats
