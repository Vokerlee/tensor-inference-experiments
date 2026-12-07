"""Bounded LOW/sparse-HIGH cache for the existing range-carry-t4-g1 selector.

The reference computes both original encodings once. Persistent cache storage
contains no full I16/I32 codes or transformed FP32 source. Sparse slots have a
fixed worst-case reservation; this is not a variable-size allocator or new codec.
Input arithmetic preserves the historical vertical-then-horizontal FP32 order.
"""

from dataclasses import dataclass

import numpy as np

from compact_f2_source_cache import TERMS, footprint as affine_footprint
from one_sided_post_precision import split256
from post_affine_control import encode as coarse_encode
from range_carry_precision import select
from raw_winograd_retention import arena
from winograd_precision_control import encode as symmetric_encode


@dataclass(frozen=True)
class HybridCache:
    low: np.ndarray
    steps: np.ndarray
    centers: np.ndarray
    counts: np.ndarray
    indices: np.ndarray
    signs: np.ndarray
    reservation: dict
    selection: list[dict]

    @property
    def windows(self):
        return self.low.shape[1]

    @property
    def groups(self):
        return self.steps.shape[0]

    @property
    def retained_bytes(self):
        return sum(
            x.nbytes
            for x in (
                self.low,
                self.steps,
                self.centers,
                self.counts,
                self.indices,
                self.signs,
            )
        )

    def decode(self, plane, window, group, destination):
        if (
            any(type(x) is not int for x in (plane, window, group))
            or plane not in range(16)
            or window not in range(self.windows)
            or group not in range(self.groups)
            or destination.dtype != np.int32
            or destination.shape != (256,)
        ):
            raise ValueError(
                "valid source address and caller-owned I32 K256 scratch required"
            )
        first = group * 256
        destination[:] = self.low[plane, window, first : first + 256]
        count = int(self.counts[group, plane, window])
        assert 0 <= count <= 4
        previous = -1
        for i in range(count):
            position = int(self.indices[group, plane, window, i])
            sign = int(self.signs[group, plane, window, i])
            assert position > previous and sign in (-1, 1)
            destination[position] += 256 * sign
            previous = position
        center = self.centers[group, plane, window]
        assert count == 0 or center == 0
        return self.steps[group, plane, window], center


def footprint(shape, *, im2col_reserve_bytes, argument_budget_bytes=2 * 1024**2):
    base = affine_footprint(
        shape,
        im2col_reserve_bytes=im2col_reserve_bytes,
        argument_budget_bytes=argument_budget_bytes,
    )
    rows = 16 * base["windows"] * base["groups"]
    sizes = {
        name: entry["bytes"] for name, entry in base["argument_components"].items()
    }
    sizes.update(high_counts=rows, high_indices=4 * rows, high_signs=4 * rows)
    slots, reserved = arena(sizes)
    return dict(
        **{
            k: v
            for k, v in base.items()
            if k
            not in (
                "argument_components",
                "argument_reserved_bytes",
                "capacity_fits",
                "encoded_cache_logical_bytes",
                "source_division_values",
            )
        },
        argument_components=slots,
        argument_reserved_bytes=reserved,
        capacity_fits=reserved <= argument_budget_bytes,
        encoded_cache_logical_bytes=base["encoded_cache_logical_bytes"] + 9 * rows,
        source_division_values=2 * base["source_division_values"],
        sparse_capacity_entries=4 * rows,
        source_policy="range-carry-t4-g1",
        input_transform_order="vertical-then-horizontal",
        frontend_scope="Both historical DIV encodings are actually evaluated; no free shared normalizer or fused observer implementation."
    )


def prepare(patches, *, im2col_reserve_bytes, argument_budget_bytes=2 * 1024**2):
    if not isinstance(patches, np.ndarray) or patches.dtype != np.float32:
        raise ValueError("FP32 container of BF16-exact source patches required")
    live = footprint(
        patches.shape,
        im2col_reserve_bytes=im2col_reserve_bytes,
        argument_budget_bytes=argument_budget_bytes,
    )
    if not live["capacity_fits"]:
        raise ValueError("declared hybrid ARG reservation exceeds budget")
    if not np.isfinite(patches).all() or np.any(
        patches.view(np.uint32) & np.uint32(65535)
    ):
        raise ValueError("finite BF16-exact source patches required")
    regions, channels = patches.shape[:2]
    windows, groups = 4 * regions, channels // 256
    low = np.empty((16, windows, channels), np.int8)
    steps = np.empty((groups, 16, windows), np.float32)
    centers = np.empty((groups, 16, windows), np.int16)
    counts = np.empty((groups, 16, windows), np.uint8)
    indices = np.zeros((groups, 16, windows, 4), np.uint8)
    signs = np.zeros((groups, 16, windows, 4), np.int8)
    statistics = [{} for _ in range(groups)]
    constants = {
        "threshold",
        "gain",
        "proposed_single_row_source_trial_and_packet_bytes",
    }
    for window in range(windows):
        subtile, region = divmod(window, regions)
        y, x = 2 * (subtile // 2), 2 * (subtile % 2)
        for group in range(groups):
            first = 256 * group
            tile = patches[region, first : first + 256, y : y + 4, x : x + 4]
            for row, ((r0, a0), (r1, a1)) in enumerate(TERMS):
                vertical = a0 * tile[:, r0, :] + a1 * tile[:, r1, :]
                values = np.stack(
                    [
                        b0 * vertical[:, c0] + b1 * vertical[:, c1]
                        for (c0, b0), (c1, b1) in TERMS
                    ]
                )[:, None, :]
                selected = select(
                    values,
                    coarse_encode(values, mode="zero-point8"),
                    symmetric_encode(values, 9),
                    threshold=4,
                    gain=1.0,
                )
                lo, hi = split256(selected.codes)
                for column in range(4):
                    plane = 4 * row + column
                    positions = np.flatnonzero(hi[column, 0])
                    assert len(positions) <= 4 and (
                        not len(positions) or selected.centers[column, 0] == 0
                    )
                    low[plane, window, first : first + 256] = lo[column, 0]
                    steps[group, plane, window] = selected.steps[column, 0]
                    centers[group, plane, window] = selected.centers[column, 0]
                    counts[group, plane, window] = len(positions)
                    indices[group, plane, window, : len(positions)] = positions
                    signs[group, plane, window, : len(positions)] = hi[
                        column, 0, positions
                    ]
                for key, value in selected.statistics.items():
                    if key in constants:
                        if key in statistics[group]:
                            assert statistics[group][key] == value
                        statistics[group][key] = value
                    else:
                        statistics[group][key] = statistics[group].get(key, 0) + value
    cache = HybridCache(low, steps, centers, counts, indices, signs, live, statistics)
    assert cache.retained_bytes == live["encoded_cache_logical_bytes"]
    for x in (low, steps, centers, counts, indices, signs):
        x.flags.writeable = False
    return cache


class PacketRows:
    """One borrowed I32 decode scratch; complete per-panel context coverage.

    This is an offline reference adapter. A hardware consumer can issue LOW
    directly and route sparse HIGH entries without constructing a wide row.
    """

    def __init__(self, cache, *, inverse, panels):
        if inverse not in ("early", "late") or type(panels) is not int or panels < 1:
            raise ValueError("inverse schedule and positive panel count required")
        self.cache, self.inverse, self.panels = cache, inverse, panels
        self.windows, self.groups = cache.windows, cache.groups
        self.scratch = np.empty(256, np.int32)
        self.seen = set()
        self.completed_panels = self.contexts = self.rows = self.packet_read_bytes = 0
        self.active = self.closed = False
        self.work = {
            k: cache.reservation[k]
            for k in ("source_range_values", "source_division_values")
        }
        self.work["range_rows"] = 16 * self.windows * self.groups

    def context(self, row, column, group):
        key = (row, column, group)
        if (
            self.active
            or self.closed
            or self.completed_panels == self.panels
            or any(type(x) is not int for x in key)
            or row not in range(4)
            or column not in range(4)
            or group not in range(self.groups)
            or key in self.seen
        ):
            raise ValueError("unique complete packet contexts must drain before reuse")
        self.active = True
        self.contexts += 1
        cursor = 0

        def get(window):
            nonlocal cursor
            if not self.active or key in self.seen or window != cursor:
                raise ValueError("packet rows must drain in source order")
            plane = 4 * row + column
            step, center = self.cache.decode(plane, window, group, self.scratch)
            count = int(self.cache.counts[group, plane, window])
            self.packet_read_bytes += 256 + 4 + 2 + 1 + 2 * count
            self.rows += 1
            cursor += 1
            view = self.scratch.view()
            view.flags.writeable = False
            if cursor == self.windows:
                self.active = False
                self.seen.add(key)
                if len(self.seen) == 16 * self.groups:
                    self.completed_panels += 1
                    self.seen.clear()
            return view, step, center

        return get

    def finish(self):
        if (
            self.closed
            or self.active
            or self.completed_panels != self.panels
            or self.seen
        ):
            raise ValueError("all packet rows and panels must complete")
        self.closed = True
        return dict(
            contexts=self.contexts,
            rows=self.rows,
            packet_read_bytes=self.packet_read_bytes,
            decoded_i32_scratch_bytes=self.scratch.nbytes,
            sparse_entries_read=int(self.cache.counts.sum()) * self.panels,
        )
