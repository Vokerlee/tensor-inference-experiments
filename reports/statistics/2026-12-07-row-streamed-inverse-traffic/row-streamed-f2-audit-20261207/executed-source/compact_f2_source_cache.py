"""Established source reuse: encode each current F2 source once as INT8.

Window-local horizontal retention preserves the direct FP32 operation graph.
Only compact codes and per-K source headers survive preparation. Declared ARG
reservations are a capacity model, not SRAM-port/packing or Python-RSS proof.
"""

from dataclasses import dataclass

import numpy as np

from common_k_precision import encode
from raw_winograd_retention import arena

TERMS = (((0, 1), (2, -1)), ((1, 1), (2, 1)), ((2, 1), (1, -1)), ((1, 1), (3, -1)))


def footprint(shape, *, im2col_reserve_bytes, argument_budget_bytes=2 * 1024**2):
    if (
        len(shape) != 4
        or any(type(v) is not int or v < 1 for v in shape)
        or shape[-2:] != (6, 6)
        or shape[1] % 256
        or type(im2col_reserve_bytes) is not int
        or im2col_reserve_bytes < 0
        or type(argument_budget_bytes) is not int
        or argument_budget_bytes < 1
    ):
        raise ValueError(
            "positive BF16 patch geometry, complete K256 groups and explicit im2col reservation required"
        )
    regions, channels, _, _ = shape
    windows = 4 * regions
    groups = channels // 256
    slots, reserved = arena(
        dict(
            disjoint_bf16_source=regions * channels * 36 * 2,
            all_coordinate_codes=16 * windows * channels,
            source_steps=groups * 16 * windows * 4,
            source_centers=groups * 16 * windows * 2,
            current_w8_bank=256 * 128,
            current_weight_steps=128 * 4,
            current_int16_weight_sums=128 * 2,
            declared_transform_encoder_scratch=64 * 1024,
            scalar_control=4096,
            im2col_reserve=im2col_reserve_bytes,
        )
    )
    return dict(
        argument_components=slots,
        argument_reserved_bytes=reserved,
        argument_budget_bytes=argument_budget_bytes,
        capacity_fits=reserved <= argument_budget_bytes,
        windows=windows,
        channels=channels,
        groups=groups,
        source_transform_fp32_additions=32 * windows * channels,
        source_division_values=16 * windows * channels,
        source_range_values=16 * windows * channels,
        encoded_cache_logical_bytes=16 * windows * channels + groups * 16 * windows * 6,
        limitations="Conservative disjoint patches retained during preparation; one encoded source reused across panels. Scratch is declared, physical allocation/ports/DMA and persistent general-memory graph state are unproved.",
    )


@dataclass(frozen=True)
class SourceCache:
    codes: np.ndarray
    steps: np.ndarray
    centers: np.ndarray
    reservation: dict


def prepare(patches, *, im2col_reserve_bytes, argument_budget_bytes=2 * 1024**2):
    if not isinstance(patches, np.ndarray) or patches.dtype != np.float32:
        raise ValueError("FP32 container of BF16-exact source patches required")
    live = footprint(
        patches.shape,
        im2col_reserve_bytes=im2col_reserve_bytes,
        argument_budget_bytes=argument_budget_bytes,
    )
    if not live["capacity_fits"]:
        raise ValueError("declared compact-cache ARG reservation exceeds budget")
    if not np.isfinite(patches).all() or np.any(
        patches.view(np.uint32) & np.uint32(0xFFFF)
    ):
        raise ValueError(
            "finite BF16-exact source patches required for two-byte source reservation"
        )
    regions, channels = patches.shape[:2]
    windows = 4 * regions
    groups = channels // 256
    codes = np.empty((16, windows, channels), np.int8)
    steps = np.empty((groups, 16, windows), np.float32)
    centers = np.empty((groups, 16, windows), np.int16)
    for window in range(windows):
        subtile, region = divmod(window, regions)
        y, x = 2 * (subtile // 2), 2 * (subtile % 2)
        for group in range(groups):
            first = group * 256
            tile = patches[region, first : first + 256, y : y + 4, x : x + 4].copy()
            for col, ((c0, b0), (c1, b1)) in enumerate(TERMS):
                horizontal = b0 * tile[:, :, c0] + b1 * tile[:, :, c1]
                values = np.stack(
                    [
                        a0 * horizontal[:, r0] + a1 * horizontal[:, r1]
                        for (r0, a0), (r1, a1) in TERMS
                    ]
                )
                source = encode(values[:, None, :], mode="zero-point8")
                planes = np.arange(4) * 4 + col
                codes[planes, window, first : first + 256] = source.codes[:, 0]
                steps[group, planes, window] = source.steps[:, 0]
                centers[group, planes, window] = source.centers[:, 0]
    assert (
        codes.nbytes + steps.nbytes + centers.nbytes
        == live["encoded_cache_logical_bytes"]
    )
    return SourceCache(codes, steps, centers, live)
