"""Current-row/column F2 sources with unchanged live affine8 quantization.

This is a numerical lifetime reference, not a physical SRAM/encoder model.
Input patches remain caller-owned and immutable. Borrowed code rows must be
consumed before advancing. Transforms and codes repeat for each output panel;
optional cohort headers retain only first-visit ranges for the same source.
"""

import numpy as np

from common_k_precision import encode
from affine_f2_header_cache import CohortHeaders
from compact_f2_source_cache import TERMS, footprint as full_footprint
from raw_winograd_retention import arena


def footprint(
    shape,
    *,
    mode,
    inverse,
    im2col_reserve_bytes,
    argument_budget_bytes=2 * 1024**2,
    header_mode="local"
):
    if mode not in ("direct", "column") or inverse not in ("early", "late"):
        raise ValueError("direct/column source and early/late inverse required")
    if header_mode not in ("local", "cohort"):
        raise ValueError("local or immutable-cohort header lifetime required")
    base = full_footprint(
        shape,
        im2col_reserve_bytes=im2col_reserve_bytes,
        argument_budget_bytes=argument_budget_bytes,
    )
    windows, groups = base["windows"], base["groups"]
    retained_groups = groups if inverse == "late" else 1
    code_rows = 4 * windows * retained_groups if mode == "column" else 0
    header_rows = 16 * windows * groups if header_mode == "cohort" else code_rows
    sizes = {
        name: entry["bytes"]
        for name, entry in base["argument_components"].items()
        if name not in ("all_coordinate_codes", "source_steps", "source_centers")
    }
    sizes.update(
        current_column_codes=code_rows * 256,
        source_steps=header_rows * 4,
        source_centers=header_rows * 2,
    )
    slots, reserved = arena(sizes)
    return dict(
        argument_components=slots,
        argument_reserved_bytes=reserved,
        argument_budget_bytes=argument_budget_bytes,
        capacity_fits=reserved <= argument_budget_bytes,
        windows=windows,
        groups=groups,
        mode=mode,
        inverse=inverse,
        header_mode=header_mode,
        encoded_cache_logical_bytes=code_rows * 256 + header_rows * 6,
        limitations="Disjoint BF16 patches and declared64KiB transform/encoder scratch; no adjacent-rectangle ownership, physical allocation, bank service, DMA or target timing proof.",
    )


class CurrentSource:
    def __init__(
        self,
        patches,
        *,
        mode,
        inverse,
        panels,
        im2col_reserve_bytes,
        argument_budget_bytes=2 * 1024**2,
        header_mode="local"
    ):
        if not isinstance(patches, np.ndarray) or patches.dtype != np.float32:
            raise ValueError("FP32 container of BF16-exact source patches required")
        self.reservation = footprint(
            patches.shape,
            mode=mode,
            inverse=inverse,
            im2col_reserve_bytes=im2col_reserve_bytes,
            argument_budget_bytes=argument_budget_bytes,
            header_mode=header_mode,
        )
        if not self.reservation["capacity_fits"]:
            raise ValueError("declared ARG reservation exceeds budget")
        if (
            type(panels) is not int
            or panels < 1
            or not np.isfinite(patches).all()
            or np.any(patches.view(np.uint32) & np.uint32(65535))
        ):
            raise ValueError("positive panels and finite BF16-exact patches required")
        self.patches = patches.view()
        self.patches.flags.writeable = False
        self.mode, self.inverse, self.panels = mode, inverse, panels
        self.windows, self.groups = (
            self.reservation["windows"],
            self.reservation["groups"],
        )
        self.position = 0
        self.active = False
        self.state = "new"
        retained = self.groups if inverse == "late" else 1
        shape = (4, self.windows, retained) if mode == "column" else (0,)
        self.codes = np.empty((*shape, 256), np.int8)
        local_shape = shape if header_mode == "local" else (0,)
        self.steps = np.empty(local_shape, np.float32)
        self.centers = np.empty(local_shape, np.int16)
        self.headers = (
            CohortHeaders(self.windows, self.groups)
            if header_mode == "cohort"
            else None
        )
        self.direct_codes = np.empty(256, np.int8)  # inside declared encoder scratch
        self.work = dict(
            contexts=0,
            rows=0,
            column_preparations=0,
            source_transform_fp32_additions=0,
            source_values_read=0,
            source_range_values=0,
            source_division_values=0,
            range_rows=0,
            source_cache_write_bytes=0,
            source_cache_read_bytes=0,
        )

    def _window(self, window, group):
        subtile, region = divmod(window, len(self.patches))
        y, x = 2 * (subtile // 2), 2 * (subtile % 2)
        return self.patches[
            region, 256 * group : 256 * (group + 1), y : y + 4, x : x + 4
        ]

    def _encode(self, values, planes, window, group):
        observe = self.headers is None or self.position < 16 * self.groups
        if self.headers is None:
            result = encode(values[:, None, :], mode="zero-point8")
        elif observe:
            result = self.headers.observe(values, planes, window, group)
        else:
            result = self.headers.reencode(values, planes, window, group)
        if observe:
            self.work["source_range_values"] += values.size
            self.work["range_rows"] += len(values)
        self.work["source_division_values"] += values.size
        return result

    def _prepare_column(self, column, group):
        selected = range(self.groups) if self.inverse == "late" else (group,)
        (c0, b0), (c1, b1) = TERMS[column]
        for local, current in enumerate(selected):
            for window in range(self.windows):
                tile = self._window(window, current)
                horizontal = b0 * tile[:, :, c0] + b1 * tile[:, :, c1]
                values = np.stack(
                    [
                        a0 * horizontal[:, r0] + a1 * horizontal[:, r1]
                        for (r0, a0), (r1, a1) in TERMS
                    ]
                )
                source = self._encode(
                    values, tuple(4 * r + column for r in range(4)), window, current
                )
                self.codes[:, window, local] = source.codes[:, 0]
                if self.headers is None:
                    self.steps[:, window, local] = source.steps[:, 0]
                    self.centers[:, window, local] = source.centers[:, 0]
                self.work["source_transform_fp32_additions"] += 8 * 256
                self.work["source_values_read"] += 8 * 256
        self.work["column_preparations"] += 1
        self.work["source_cache_write_bytes"] += (
            self.retained_bytes if self.headers is None else self.codes.nbytes
        )

    @property
    def retained_bytes(self):
        return (
            self.codes.nbytes
            + self.steps.nbytes
            + self.centers.nbytes
            + (self.headers.retained_bytes if self.headers is not None else 0)
        )

    def context(self, row, column, group):
        if (
            any(type(v) is not int for v in (row, column, group))
            or row not in range(4)
            or column not in range(4)
            or group not in range(self.groups)
        ):
            raise ValueError("integer row/column and valid K group required")
        if self.state not in ("new", "running") or self.active:
            raise ValueError("previous source context must drain before reuse")
        index = self.position % (16 * self.groups)
        if self.inverse == "early":
            expected_group, remainder = divmod(index, 16)
            expected_column, expected_row = divmod(remainder, 4)
        else:
            expected_column, remainder = divmod(index, 4 * self.groups)
            expected_row, expected_group = divmod(remainder, self.groups)
        if (row, column, group) != (expected_row, expected_column, expected_group):
            raise ValueError("source context order does not match inverse schedule")
        self.state, self.active = "running", True
        try:
            if (
                self.mode == "column"
                and row == 0
                and (self.inverse == "early" or group == 0)
            ):
                self._prepare_column(column, group)
        except Exception:
            self.state = "failed"
            raise
        cursor = 0
        token = self.position
        self.work["contexts"] += 1

        def get(window):
            nonlocal cursor
            if not self.active or token != self.position or window != cursor:
                raise ValueError("each borrowed source row must drain in order")
            try:
                if self.mode == "column":
                    local = group if self.inverse == "late" else 0
                    codes = self.codes[row, window, local].view()
                    if self.headers is None:
                        step, center = (
                            self.steps[row, window, local],
                            self.centers[row, window, local],
                        )
                    else:
                        step, center = self.headers.receiver(
                            4 * row + column, window, group
                        )
                    self.work["source_cache_read_bytes"] += (
                        262 if self.headers is None else 256
                    )
                else:
                    tile = self._window(window, group)
                    (r0, a0), (r1, a1) = TERMS[row]
                    (c0, b0), (c1, b1) = TERMS[column]
                    left = b0 * tile[:, r0, c0] + b1 * tile[:, r0, c1]
                    right = b0 * tile[:, r1, c0] + b1 * tile[:, r1, c1]
                    values = a0 * left + a1 * right
                    source = self._encode(
                        values[None], (4 * row + column,), window, group
                    )
                    self.direct_codes[:] = source.codes[0, 0]
                    codes = self.direct_codes.view()
                    step, center = source.steps[0, 0], source.centers[0, 0]
                    self.work["source_transform_fp32_additions"] += 3 * 256
                    self.work["source_values_read"] += 4 * 256
                codes.flags.writeable = False
                cursor += 1
                self.work["rows"] += 1
                if cursor == self.windows:
                    self.active = False
                    self.position += 1
                    if self.position == self.panels * 16 * self.groups:
                        self.state = "ready"
                return codes, step, center
            except Exception:
                self.state = "failed"
                raise

        return get

    def finish(self):
        if self.state != "ready" or self.active:
            raise ValueError("all source contexts and rows must complete")
        assert self.retained_bytes == self.reservation["encoded_cache_logical_bytes"]
        extra = {}
        if self.headers is not None:
            header_work = self.headers.finish()
            self.work["source_cache_write_bytes"] += header_work["header_write_bytes"]
            self.work["source_cache_read_bytes"] += (
                header_work["encoder_header_read_bytes"]
                + header_work["receiver_header_read_bytes"]
            )
            extra["cohort_headers"] = header_work
        self.state = "complete"
        return dict(
            **self.work,
            retained_cache_bytes=self.retained_bytes,
            direct_code_scratch_bytes=self.direct_codes.nbytes,
            argument_reservation=self.reservation,
            **extra
        )
