"""Four spatial planes and O(N) row scratch for isolated raw-role returns.

Fixed isolate1 only. Explicit phase/row checks preserve the previous FP32 scale
and spatial order. This semantic receiver is not a finite-port schedule.
"""

import numpy as np

from axis_scaled_scatter import DOT_LIMIT


class RoleRetirement:
    def __init__(self, *, groups, windows, outputs):
        if (
            any(type(x) is not int or x < 1 for x in (groups, windows, outputs))
            or outputs > 128
        ):
            raise ValueError("positive groups/windows and N<=128 required")
        self.groups, self.windows, self.outputs = groups, windows, outputs
        self.spatial = np.empty((windows, outputs, 2, 2), np.float32)
        self.live = np.zeros((windows, 2, 2), bool)
        self.pair = np.empty((2, outputs), np.float32)
        self.sigma = np.empty(outputs, np.float32)
        self.completed = 0
        self.group = -1
        self.column = None
        self.scale_multiplies = self.scale_formations = self.fallbacks = 0
        self.additions = self.assignments = self.signs = self.zero_fills = 0
        self.returns = 0
        self.scratch_assignments = 0

    def begin_group(self, group, steps, weights, mode, outlier, active):
        if (
            group != self.group + 1
            or self.completed != 4 * group
            or group >= self.groups
            or self.column is not None
        ):
            raise ValueError("next complete K group required")
        if (
            steps.dtype != np.float32
            or steps.shape != (16, self.windows)
            or weights.dtype != np.float32
            or weights.shape != (16, self.outputs)
            or active.dtype != bool
            or active.shape != steps.shape
            or mode.shape != (4, self.windows)
            or outlier.shape != mode.shape
            or np.any(mode != 2)
            or np.any(outlier != 1)
            or any(not np.isfinite(a).all() or np.any(a <= 0) for a in (steps, weights))
        ):
            raise ValueError(
                "finite fixed-isolate1 scales and matching support required"
            )
        for j in range(4):
            if not np.all(steps[[j, j + 8, j + 12]] == steps[j]) or not np.all(
                weights[[j, j + 8, j + 12]] == weights[j]
            ):
                raise ValueError("remaining coordinates require common operand scales")
        self.steps, self.weights, self.active = (
            steps.copy(),
            weights.copy(),
            active.copy(),
        )
        self.group = group

    def begin_column(self, column):
        if (
            self.column is not None
            or self.group < 0
            or self.completed != self.group * 4 + column
            or column not in range(4)
        ):
            raise ValueError("next inverse column required")
        self.column, self.isolated_done, self.next_row = column, False, 0

    def _value(self, value, limit):
        if (
            value.dtype != np.float32
            or value.shape != (self.outputs,)
            or not np.isfinite(value).all()
            or np.any(value != np.rint(value))
            or np.any(np.abs(value) > limit)
        ):
            raise ValueError("bounded integer-valued FP32 return vector required")

    def _spatial(self, window, row, value):
        j = self.column
        for x in range(2):
            if (x == 0 and j == 3) or (x == 1 and j == 0):
                continue
            negative = x == 1 and j >= 2
            target = self.spatial[window, :, row, x]
            if not self.live[window, row, x]:
                if negative:
                    np.subtract(np.float32(0), value, out=target)
                    self.signs += self.outputs
                else:
                    target[:] = value
                self.assignments += self.outputs
                self.live[window, row, x] = True
            else:
                (np.subtract if negative else np.add)(target, value, out=target)
                self.additions += self.outputs

    def isolated(self, rows, values):
        if (
            self.column is None
            or self.isolated_done
            or rows.dtype.kind not in "iu"
            or not np.array_equal(rows, np.flatnonzero(self.active[4 + self.column]))
            or values.shape != (len(rows), self.outputs)
        ):
            raise ValueError(
                "one complete supported isolated-coordinate phase required"
            )
        for row, value in zip(rows, values):
            self._value(value, DOT_LIMIT)
            current = self.pair[0]
            current[:] = value
            self.scratch_assignments += self.outputs
            with np.errstate(over="ignore", under="ignore"):
                current *= self.steps[4 + self.column, row]
                current *= self.weights[4 + self.column]
            self.scale_multiplies += 2 * self.outputs
            if not np.isfinite(current).all():
                raise ValueError("isolated scale path exceeded finite FP32")
            for output_row in range(2):
                self._spatial(row, output_row, current)
        self.returns += len(rows)
        self.isolated_done = True

    def roles(self, row, packets):
        if (
            self.column is None
            or not self.isolated_done
            or row != self.next_row
            or row >= self.windows
        ):
            raise ValueError(
                "isolated phase followed by ordered complete role rows required"
            )
        j = self.column
        present = np.asarray(
            [
                self.active[j, row] or self.active[8 + j, row],
                self.active[8 + j, row] or self.active[12 + j, row],
            ]
        )
        received = np.zeros(2, bool)
        for value, routes in packets:
            self._value(value, 2 * DOT_LIMIT)
            if not routes:
                raise ValueError("each return must have a destination")
            for destination, sign in routes:
                if (
                    destination not in (0, 1)
                    or sign not in (-1, 1)
                    or received[destination]
                    or not present[destination]
                ):
                    raise ValueError("unique live signed role routes required")
                if sign == -1:
                    np.subtract(
                        np.float32(0),
                        value,
                        out=self.pair[destination],
                    )
                    self.signs += self.outputs
                else:
                    self.pair[destination] = value
                received[destination] = True
                self.scratch_assignments += self.outputs
            self.returns += 1
        if not np.array_equal(received, present):
            raise ValueError("all and only supported roles must arrive")
        self._scale_roles(row, present)
        self.next_row += 1

    def _scale_roles(self, row, present):
        """Retire the two row scratch roles without changing FP32 association."""
        j = self.column
        shared = False
        if present.all():
            with np.errstate(over="ignore", under="ignore"):
                np.multiply(self.steps[j, row], self.weights[j], out=self.sigma)
            self.scale_multiplies += self.outputs
            self.scale_formations += self.outputs
            shared = bool(np.isfinite(self.sigma).all() and np.all(self.sigma > 0))
            self.fallbacks += int(not shared)
        for destination in np.flatnonzero(present):
            current = self.pair[destination]
            with np.errstate(over="ignore", under="ignore"):
                if shared:
                    current *= self.sigma
                    self.scale_multiplies += self.outputs
                else:
                    current *= self.steps[j, row]
                    current *= self.weights[j]
                    self.scale_multiplies += 2 * self.outputs
            if not np.isfinite(current).all():
                raise ValueError("role scaling exceeded finite FP32")
            self._spatial(row, destination, current)

    def finish_column(self):
        if (
            self.column is None
            or not self.isolated_done
            or self.next_row != self.windows
        ):
            raise ValueError("complete column required before release")
        self.column = None
        self.completed += 1

    def finish(self):
        if self.column is not None or self.completed != self.groups * 4:
            raise ValueError("all group/column contributions required")
        for m, y, x in np.argwhere(~self.live):
            self.spatial[m, :, y, x] = 0
            self.zero_fills += self.outputs
            self.live[m, y, x] = True
        if not np.isfinite(self.spatial).all():
            raise ValueError("spatial accumulation exceeded finite FP32")
        return self.spatial

    def report(self):
        return dict(
            consumer_spatial_bytes=self.spatial.nbytes,
            consumer_row_scratch_bytes=self.pair.nbytes,
            scale_scratch_vector_bytes=self.sigma.nbytes,
            scalar_scale_multiplies=self.scale_multiplies,
            scalar_scale_product_formations=self.scale_formations,
            scale_exception_fallbacks=self.fallbacks,
            spatial_scalar_additions=self.additions,
            consumer_scalar_assignments=self.assignments,
            consumer_leading_scalar_negations=self.signs,
            scalar_zero_synthesis=self.zero_fills,
            fixed_return_vectors=self.returns,
            consumer_scratch_scalar_assignments=self.scratch_assignments,
            integer_to_fp32_return_scalars=self.returns * self.outputs,
            consumer_metadata_bytes=self.steps.nbytes
            + self.weights.nbytes
            + self.active.nbytes
            + self.live.nbytes,
        )
