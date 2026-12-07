"""Batched CPU numerical oracle for the existing K256/N128 digit contract.

Batching changes software execution only. M-row code/product arrays are oracle
workspace, not proposed matrix-interface buffers or a hardware speed model.
Only present digits execute integer products; no product selects precision.
"""

from dataclasses import dataclass

import numpy as np
import torch

from one_sided_post_precision import split256


@dataclass(frozen=True)
class Products:
    integer: np.ndarray
    retired: np.ndarray
    presence: np.ndarray
    work: dict


@torch.inference_mode()
def products(codes, exponents, weight_codes, weight_steps):
    if (
        codes.dtype != np.int32
        or codes.ndim != 2
        or not 1 <= codes.shape[1] <= 256
        or not len(codes)
        or exponents.dtype != np.int32
        or exponents.shape != (len(codes),)
        or np.any(np.abs(exponents.astype(np.int64)) > 1000)
        or weight_codes.dtype != np.int32
        or weight_codes.ndim != 2
        or not 1 <= len(weight_codes) <= 128
        or weight_codes.shape[1] != codes.shape[1]
        or np.any(np.abs(weight_codes.astype(np.int64)) > 127)
        or weight_steps.dtype != np.float32
        or weight_steps.shape != (len(weight_codes),)
        or not np.isfinite(weight_steps).all()
        or np.any(weight_steps <= 0)
    ):
        raise ValueError(
            "bounded I32 source rows/exponents and symmetric W8 N128 bank required"
        )
    low, high = split256(codes)
    present = np.any(low != 0, axis=1).astype(np.uint8) | (
        np.any(high != 0, axis=1).astype(np.uint8) << 1
    )
    active_weight = bool(np.any(weight_codes))
    rhs = torch.zeros((256, 128), dtype=torch.int8)
    rhs[: codes.shape[1], : len(weight_codes)] = torch.from_numpy(
        weight_codes.T.astype(np.int8)
    )
    dots = []
    counts = []
    software_calls = peak_lhs = 0
    for part, digits in enumerate((low, high)):
        indices = (
            np.flatnonzero((present & (1 << part)) != 0)
            if active_weight
            else np.empty(0, np.int64)
        )
        dot = np.zeros((len(codes), len(weight_codes)), np.int32)
        if len(indices):
            lhs = torch.zeros((len(indices), 256), dtype=torch.int8)
            lhs[:, : codes.shape[1]] = torch.from_numpy(digits[indices].copy())
            result = torch._int_mm(lhs, rhs)
            dot[indices] = result.numpy()[:, : len(weight_codes)]
            software_calls += 1
            peak_lhs = max(peak_lhs, lhs.numel())
        dots.append(dot)
        counts.append(len(indices))
    integer = dots[0] + np.int32(256) * dots[1]
    merged = dots[1].astype(np.float32)
    np.ldexp(merged, 8, out=merged)
    np.add(merged, dots[0].astype(np.float32), out=merged)
    merged[merged == 0] = 0
    # Offline check of computed dots only, never another matrix multiplication.
    np.testing.assert_array_equal(
        merged.view(np.uint32), integer.astype(np.float32).view(np.uint32)
    )
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        np.ldexp(merged, exponents[:, None], out=merged)
        np.multiply(merged, weight_steps[None], out=merged)
    if not np.isfinite(merged).all():
        raise ArithmeticError("batched retirement exceeded finite FP32")
    return Products(
        integer,
        merged,
        present,
        dict(
            low_vectors=counts[0],
            high_vectors=counts[1],
            issued_vectors=sum(counts),
            software_integer_matmul_calls=software_calls,
            zero_coordinate_rows=int(np.count_nonzero(present == 0)),
            zero_weight_coordinate_rows=len(codes) if not active_weight else 0,
            merged_coordinate_vectors=len(codes),
            paired_merge_scalar_additions=(
                int(np.count_nonzero(present == 3)) * len(weight_codes)
                if active_weight
                else 0
            ),
            peak_oracle_lhs_bytes=peak_lhs,
            oracle_padded_rhs_bytes=rhs.numel(),
        ),
    )
