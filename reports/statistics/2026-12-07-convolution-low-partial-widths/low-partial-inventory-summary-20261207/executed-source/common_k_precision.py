"""Bounded NumPy controls for shared-scale F2 reductions over K256 groups.

Common per-channel weight scales and integer K accumulation are established
baselines. The adaptive control uses current rows only; it is not a hardware
schedule. Direct FP32 division encodes both trial grids, with no free shared
normalizer assumed. Independent verification products never select precision.
"""

from dataclasses import dataclass

import numpy as np

from producer_affine_quant import containing_steps
from winograd_column_scatter import ColumnScatter, assemble_tiles


@dataclass(frozen=True)
class Source:
    codes: np.ndarray
    steps: np.ndarray
    centers: np.ndarray | None = None
    coarse: np.ndarray | None = None


def direct_frontend(patches):
    """The current three-add FP32 graph, with four tile-major subwindows."""
    if (
        patches.dtype != np.float32
        or patches.ndim != 4
        or patches.shape[2:] != (6, 6)
        or min(patches.shape) < 1
        or not np.isfinite(patches).all()
    ):
        raise ValueError("finite FP32 [regions,C,6,6] patches required")
    terms = (((0, 1), (2, -1)), ((1, 1), (2, 1)), ((2, 1), (1, -1)), ((1, 1), (3, -1)))
    windows = np.concatenate(
        [patches[:, :, y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
    )
    result = np.empty((16, len(windows), patches.shape[1]), np.float32)
    for i, ((r0, a0), (r1, a1)) in enumerate(terms):
        for j, ((c0, b0), (c1, b1)) in enumerate(terms):
            left = b0 * windows[:, :, r0, c0] + b1 * windows[:, :, r0, c1]
            right = b0 * windows[:, :, r1, c0] + b1 * windows[:, :, r1, c1]
            result[4 * i + j] = a0 * left + a1 * right
    if not np.isfinite(result).all():
        raise ValueError("FP32 source transform overflow")
    return result


def encode(values, *, mode):
    """Observe complete current K; nested mode selects separately per K256.

    Coarse Sc contains absmax/127, fine Sf=Sc/2. Fine is used only when
    1..4 entries overflow signed8 in that K group. Both direct DIV encodings
    are evaluated. Zero-point8 retains the historical zero-containing rule.
    """
    if (
        values.dtype != np.float32
        or values.ndim != 3
        or values.shape[0] != 16
        or min(values.shape) < 1
        or values.shape[-1] not in (256, 512)
        or not np.isfinite(values).all()
        or mode not in ("zero-point8", "symmetric8", "nested-s4")
    ):
        raise ValueError("finite sixteen-plane FP32 K256/K512 source required")
    if mode == "zero-point8":
        lower = np.minimum(values.min(-1), np.float32(0))
        upper = np.maximum(values.max(-1), np.float32(0))
        span = upper.astype(np.float64) - lower.astype(np.float64)
        _, steps = containing_steps(span, 255, False)
        zero = np.clip(np.rint(-lower / steps), 0, 255).astype(np.int16)
        zero = np.where(span == 0, 128, zero).astype(np.int16)
        unsigned = np.clip(np.rint(values / steps[..., None]) + zero[..., None], 0, 255)
        return Source(
            (unsigned.astype(np.int16) - 128).astype(np.int32), steps, 128 - zero
        )
    maximum = np.max(np.abs(values), axis=-1).astype(np.float64)
    _, steps = containing_steps(maximum, 127, False)
    coarse = np.rint(values / steps[..., None]).astype(np.int32)
    if mode == "symmetric8":
        return Source(coarse, steps)
    fine_steps = np.ldexp(steps, -1)
    if np.any(fine_steps < np.finfo(np.float32).tiny):
        raise ValueError("normal fine steps required; retain a fallback")
    fine = np.rint(values / fine_steps[..., None]).astype(np.int32)
    if np.abs(fine).max() > 254:
        raise ValueError("nested code exceeds the declared absolute bound")
    grouped = fine.reshape(*fine.shape[:-1], -1, 256)
    degree = np.count_nonzero((grouped + 128) // 256, axis=-1)
    chosen = (degree > 0) & (degree <= 4)
    codes = np.where(np.repeat(chosen, 256, axis=-1), fine, coarse)
    return Source(codes, fine_steps, coarse=~chosen)


def _dot(codes, weights, work, observe_low=None):
    """Execute signed8 LOW plus sparse HIGH before exact INT32 retirement."""
    high = (codes + 128) // 256
    low = (codes - 256 * high).astype(np.int8)
    result = (low.astype(np.float32) @ weights.astype(np.float32)).astype(np.int32)
    if observe_low is not None:
        source_view, result_view = low.view(), result.view()
        source_view.setflags(write=False)
        result_view.setflags(write=False)
        observe_low(source_view, result_view, weights.shape[-1])
    work["low_array_vectors"] += int(np.any(low != 0, axis=-1).sum())
    for row in np.flatnonzero(np.any(high != 0, axis=-1)):
        positions = np.flatnonzero(high[row])
        correction = np.zeros(weights.shape[-1], np.int32)
        for position in positions:
            correction += np.int32(high[row, position]) * weights[position].astype(
                np.int32
            )
        result[row] += np.int32(256) * correction
        work["sparse_high_vectors"] += 1
        work["sparse_128_lane_steps"] += len(positions)
    # Offline independent FP64 dot: bounded integer products are exact here.
    expected = codes.astype(np.float64) @ weights.astype(np.float64)
    np.testing.assert_array_equal(result, expected)
    work["independent_dot_words_checked"] += result.size
    return result


def receive(
    sources,
    weight_codes,
    weight_steps,
    *,
    deferred,
    bias=None,
    reduction="integer",
    observe_low=None,
):
    """Legal K256/N128 panels, early inverse or common-grid K accumulation.

    Deferred mode needs identical source scales/centers and weight scales
    across groups. Nested grids align coarse groups by two in INT32. The
    K512 absolute-product bound is <2**24; K1024 is explicitly unsupported.
    Affine full-K SUMW uses INT32, unlike the old K256 INT16 table.
    Source-scaled FP32 reduction allows local activation grids and common W
    steps. Fully-scaled FP32 reduction preserves both local quantizers.
    Optional read-only LOW-dot observations are offline diagnostics before
    HIGH/offset/scale processing; they never select runtime precision.
    """
    w, s = weight_codes, weight_steps
    if (
        w.dtype != np.int8
        or w.ndim != 3
        or w.shape[0] != 16
        or w.shape[1] not in (256, 512)
        or w.shape[2] % 128
        or min(w.shape) < 1
        or np.any(w == -128)
        or s.dtype != np.float32
        or s.shape != (w.shape[1] // 256, 16, w.shape[2])
        or not np.isfinite(s).all()
        or np.any(s <= 0)
        or type(deferred) is not bool
        or reduction not in ("integer", "source-scaled", "fully-scaled")
        or (not deferred and reduction != "integer")
    ):
        raise ValueError(
            "symmetric W8 K256/K512 and positive per-group FP32 steps required"
        )
    groups = len(s)
    if len(sources) != groups:
        raise ValueError("one source per K256 group required")
    windows = sources[0].codes.shape[1]
    for source in sources:
        if (
            source.codes.dtype != np.int32
            or source.codes.shape != (16, windows, 256)
            or np.abs(source.codes.astype(np.int64)).max() > 254
            or source.steps.dtype != np.float32
            or source.steps.shape != (16, windows)
            or np.any(source.steps <= 0)
            or not np.isfinite(source.steps).all()
            or windows % 4
            or windows < 4
            or (source.centers is not None and source.coarse is not None)
            or (
                source.centers is not None
                and (
                    source.centers.dtype != np.int16
                    or source.centers.shape != (16, windows)
                    or np.abs(source.centers.astype(np.int32)).max() > 128
                    or np.abs(source.codes).max() > 128
                )
            )
            or (
                source.coarse is not None
                and (
                    source.coarse.dtype != np.bool_
                    or source.coarse.shape != (16, windows)
                )
            )
        ):
            raise ValueError(
                "bounded K256 source rows and valid optional metadata required"
            )
        if source.centers is not None and (
            np.any(source.codes > 127)
            or np.abs(source.codes + source.centers[..., None]).max() > 255
        ):
            raise ValueError(
                "affine signed8 codes must reconstruct bounded integer rows"
            )
        if source.coarse is not None and np.any(
            np.abs(source.codes)[source.coarse] > 127
        ):
            raise ValueError("coarse rows must fit symmetric signed8")
    if deferred:
        for group in range(1, groups):
            if reduction != "fully-scaled" and not np.array_equal(s[group], s[0]):
                raise ValueError("deferred reduction needs common weight scales")
            for name in ("steps", "centers") if reduction == "integer" else ():
                if not np.array_equal(
                    getattr(sources[group], name), getattr(sources[0], name)
                ):
                    raise ValueError("deferred reduction needs common source grids")
    outputs = w.shape[-1]
    work = dict(
        low_array_vectors=0,
        sparse_high_vectors=0,
        sparse_128_lane_steps=0,
        independent_dot_words_checked=0,
        k_integer_additions=0,
        k_fp32_additions=0,
        inverse_fp32_additions=0,
        source_scale_products=0,
        weight_scale_products=0,
        affine_correction_vectors=0,
        sumw_context_bytes=0,
    )
    result = np.empty((windows // 4, outputs, 4, 4), np.float32)
    for panel in range(0, outputs, 128):
        scatter = ColumnScatter(
            groups=1 if deferred else groups, windows=windows, outputs=128
        )
        columns = np.empty((groups, 16, windows, 128), np.float32)
        for group, source in enumerate(sources):
            for plane in range(16):
                weights = w[plane, 256 * group : 256 * (group + 1), panel : panel + 128]
                integer = _dot(source.codes[plane], weights, work, observe_low)
                if source.coarse is not None:
                    integer *= np.where(source.coarse[plane, :, None], 2, 1).astype(
                        np.int32
                    )
                if source.centers is not None and (
                    not deferred or reduction != "integer"
                ):
                    sums = weights.sum(axis=0, dtype=np.int32)
                    integer += source.centers[plane, :, None].astype(np.int32) * sums
                    work["affine_correction_vectors"] += int(
                        np.count_nonzero(source.centers[plane])
                    )
                    work["sumw_context_bytes"] += 128 * 2
                assert np.abs(integer).max() < 2**24
                columns[group, plane] = integer
                if not deferred or reduction != "integer":
                    columns[group, plane] *= source.steps[plane, :, None]
                    work["source_scale_products"] += integer.size
                    if not deferred or reduction == "fully-scaled":
                        columns[group, plane] *= s[group, plane, panel : panel + 128]
                        work["weight_scale_products"] += integer.size
        if deferred and reduction == "integer":
            merged = columns[0].astype(np.int32)
            for group in range(1, groups):
                merged += columns[group].astype(np.int32)
                work["k_integer_additions"] += merged.size
            source = sources[0]
            if source.centers is not None:
                sums = w[:, :, panel : panel + 128].sum(axis=1, dtype=np.int32)
                merged += source.centers[..., None].astype(np.int32) * sums[:, None]
                work["affine_correction_vectors"] += int(
                    np.count_nonzero(source.centers)
                )
                work["sumw_context_bytes"] += sums.nbytes
            assert np.abs(merged).max() < 2**24
            products = merged.astype(np.float32) * source.steps[..., None]
            products *= s[0, :, None, panel : panel + 128]
            work["source_scale_products"] += merged.size
            work["weight_scale_products"] += merged.size
            columns = products[None]
        elif deferred:
            merged = columns[0].copy()
            for group in range(1, groups):
                np.add(merged, columns[group], out=merged)
                work["k_fp32_additions"] += merged.size
            if reduction == "source-scaled":
                merged *= s[0, :, None, panel : panel + 128]
                work["weight_scale_products"] += merged.size
            columns = merged[None]
        for group in range(len(columns)):
            for column in range(4):
                scatter.push(group, column, columns[group, np.arange(4) * 4 + column])
        result[:, panel : panel + 128] = assemble_tiles(scatter.finish())
        work["inverse_fp32_additions"] += scatter.scalar_additions
    if bias is not None:
        if (
            bias.dtype != np.float32
            or bias.shape != (outputs,)
            or not np.isfinite(bias).all()
        ):
            raise ValueError("finite FP32 output bias required")
        result += bias[None, :, None, None]
    if not np.isfinite(result).all():
        raise ValueError("FP32 receiver overflow")
    return result, work
