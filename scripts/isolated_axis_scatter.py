"""Stream isolated-coordinate F2 inverse contributions with explicit state costs.

Spatial layout scatters the isolated product early and retains six main FP32
planes. Vertical layout retains a seventh plane and merges before horizontal
scatter. Both consume each existing integer-valued dot once. These are semantic
buffer/arithmetic references, not physical bank allocations or chip timings.
"""

import numpy as np

from axis_scaled_scatter import DOT_LIMIT
from winograd_online_scatter import OnlineColumnScatter

ROLES = ((1, 1, 1, 0), (0, 1, -1, -1))


class IsolatedAxisScatter(OnlineColumnScatter):
    def __init__(self, *, layout="spatial", **shape):
        super().__init__(**shape)
        if layout not in ("spatial", "vertical"):
            raise ValueError(
                "explicit spatial or vertical isolated retirement required"
            )
        self.layout = layout
        self.isolated = (
            np.empty((self.windows, self.outputs), np.float32)
            if layout == "vertical"
            else None
        )
        self.spatial_live = np.zeros((self.windows, 2, 2), bool)
        self.vertical_live = np.zeros((2, self.windows), bool)
        self.isolated_live = np.zeros(self.windows, bool)
        self.group = -1
        self.scale_multiplies = self.scale_formations = self.scale_fallbacks = 0
        self.vertical_additions = self.spatial_additions = 0
        self.assignments = self.negations = self.zero_fills = 0

    @property
    def retained_bytes(self):
        return super().retained_bytes + (
            0 if self.isolated is None else self.isolated.nbytes
        )

    def begin_group(self, group, steps, weights, mode, outlier, active, weight_active):
        if (
            group != self.group + 1
            or self.calls != group * 16 * self.windows
            or group >= self.groups
            or steps.dtype != np.float32
            or steps.shape != (16, self.windows)
            or weights.dtype != np.float32
            or weights.shape != (16, self.outputs)
            or mode.shape != (4, self.windows)
            or mode.dtype != np.uint8
            or np.any(mode > 2)
            or outlier.shape != mode.shape
            or outlier.dtype.kind not in "iu"
            or np.any(outlier > 3)
            or np.any(outlier < 0)
            or active.dtype != bool
            or active.shape != steps.shape
            or weight_active.dtype != bool
            or weight_active.shape != (16,)
            or any(not np.isfinite(a).all() or np.any(a <= 0) for a in (steps, weights))
        ):
            raise ValueError(
                "next group and matching finite scales/modes/support required"
            )
        self._validate_weights(weights, mode, outlier)
        for j in range(4):
            for m in range(self.windows):
                indices = [i for i in range(4) if mode[j, m] == 1 or i != outlier[j, m]]
                if mode[j, m] and not np.all(
                    steps[j::4, m][indices] == steps[j::4, m][indices[0]]
                ):
                    raise ValueError("shared source scales disagree with the mode")
        self.steps, self.weights = steps.copy(), weights.copy()
        self.mode, self.outlier = mode.copy(), outlier.copy()
        self.active = active.copy() & weight_active[:, None]
        self.group = group

    def _validate_weights(self, weights, mode, outlier):
        for j in range(4):
            if not np.all(weights[j::4] == weights[j]):
                raise ValueError("prepared weights must share each inverse-axis scale")

    def _isolated_weight(self, column, window):
        return self.weights[column]

    def _assign(self, target, value, sign):
        if sign == 1:
            target[:] = value
        else:
            # One FP32 zero subtraction gives the required positive-zero
            # canonicalization without a separate per-lane zero scan/write.
            np.subtract(np.float32(0), value, out=target)
            self.negations += self.outputs
        self.assignments += self.outputs

    def _spatial(self, column, window, row, value, sign=1):
        for x in range(2):
            if (x == 0 and column == 3) or (x == 1 and column == 0):
                continue
            coefficient = sign * (-1 if x == 1 and column >= 2 else 1)
            target = self.spatial[window, :, row, x]
            if not self.spatial_live[window, row, x]:
                self._assign(target, value, coefficient)
                self.spatial_live[window, row, x] = True
            else:
                operation = np.add if coefficient == 1 else np.subtract
                operation(target, value, out=target)
                self.spatial_additions += self.outputs

    def _vertical(self, coordinate, window, value):
        for row, coefficients in enumerate(ROLES):
            sign = coefficients[coordinate]
            if not sign:
                continue
            target = self.vertical[row, window]
            if not self.vertical_live[row, window]:
                self._assign(target, value, sign)
                self.vertical_live[row, window] = True
            else:
                operation = np.add if sign == 1 else np.subtract
                operation(target, value, out=target)
                self.vertical_additions += self.outputs

    def _early(self, value, alpha, beta):
        with np.errstate(over="ignore", under="ignore"):
            result = value * alpha
            np.multiply(result, beta, out=result)
        self.scale_multiplies += 2 * self.outputs
        if not np.isfinite(result).all():
            raise ValueError("selected scale path exceeded finite FP32")
        return result

    def _shared(self, window, alpha, beta):
        live = np.flatnonzero(self.vertical_live[:, window])
        sigma = None
        if len(live) == 2:
            with np.errstate(over="ignore", under="ignore"):
                sigma = alpha * beta
            self.scale_multiplies += self.outputs
            self.scale_formations += self.outputs
            if not np.isfinite(sigma).all() or np.any(sigma <= 0):
                sigma = None
                self.scale_fallbacks += 1
        for row in live:
            value = self.vertical[row, window]
            if sigma is None:
                with np.errstate(over="ignore", under="ignore"):
                    np.multiply(value, alpha, out=value)
                    np.multiply(value, beta, out=value)
                self.scale_multiplies += 2 * self.outputs
            else:
                np.multiply(value, sigma, out=value)
                self.scale_multiplies += self.outputs
            if not np.isfinite(value).all():
                raise ValueError("shared scale path exceeded finite FP32")

    def _retire_vertical_split(self, column, window, outlier):
        other = next(i for i in range(4) if i != outlier)
        alpha = self.steps[4 * other + column, window]
        for row in np.flatnonzero(self.vertical_live[:, window]):
            np.multiply(
                self.vertical[row, window], alpha, out=self.vertical[row, window]
            )
            self.scale_multiplies += self.outputs
        if self.isolated_live[window]:
            isolated = self.isolated[window]
            np.multiply(
                isolated, self.steps[4 * outlier + column, window], out=isolated
            )
            self.scale_multiplies += self.outputs
            self._vertical(outlier, window, isolated)
        for row in np.flatnonzero(self.vertical_live[:, window]):
            value = self.vertical[row, window]
            np.multiply(value, self.weights[column], out=value)
            self.scale_multiplies += self.outputs
            if not np.isfinite(value).all():
                raise ValueError("vertical split exceeded finite FP32")

    def push(self, group, column, coordinate, window, value):
        plane, expected_window = divmod(self.calls, self.windows)
        gc, expected_coordinate = divmod(plane, 4)
        expected_group, expected_column = divmod(gc, 4)
        if (
            (group, column, coordinate, window)
            != (expected_group, expected_column, expected_coordinate, expected_window)
            or group != self.group
            or group >= self.groups
            or value.dtype != np.float32
            or value.shape != (self.outputs,)
            or not np.isfinite(value).all()
            or np.any(value != np.rint(value))
            or np.any(np.abs(value) > DOT_LIMIT)
            or any(np.shares_memory(value, a) for a in (self.spatial, self.vertical))
            or (self.isolated is not None and np.shares_memory(value, self.isolated))
        ):
            raise ValueError(
                "bounded independent INT8 dot in K/j/i/window order required"
            )
        if coordinate == 0:
            self.vertical_live[:, window] = False
            self.isolated_live[window] = False
        current_mode = self.mode[column, window]
        outlier = self.outlier[column, window]
        present = self.active[4 * coordinate + column, window]
        if not present and np.any(value):
            raise ValueError("known-zero support disagrees with returned dot")
        if present:
            if current_mode == 2 and coordinate == outlier:
                if self.layout == "vertical":
                    self.isolated[window] = value
                    self.isolated_live[window] = True
                    self.assignments += self.outputs
                else:
                    scaled = self._early(
                        value,
                        self.steps[4 * coordinate + column, window],
                        self._isolated_weight(column, window),
                    )
                    for row, coefficients in enumerate(ROLES):
                        if coefficients[coordinate]:
                            self._spatial(
                                column, window, row, scaled, coefficients[coordinate]
                            )
            else:
                current = (
                    self._early(
                        value,
                        self.steps[4 * coordinate + column, window],
                        self.weights[column],
                    )
                    if current_mode == 0
                    else value
                )
                self._vertical(coordinate, window, current)
        if coordinate == 3:
            if current_mode == 2 and self.layout == "vertical":
                self._retire_vertical_split(column, window, outlier)
            elif current_mode:
                other = next(i for i in range(4) if current_mode == 1 or i != outlier)
                self._shared(
                    window, self.steps[4 * other + column, window], self.weights[column]
                )
            for row in np.flatnonzero(self.vertical_live[:, window]):
                self._spatial(column, window, row, self.vertical[row, window])
        self.calls += 1

    def finish(self):
        if self.calls != self.groups * 16 * self.windows:
            raise ValueError("all K/j/i/window contributions required")
        for m, y, x in np.argwhere(~self.spatial_live):
            self.spatial[m, :, y, x] = np.float32(0)
            self.zero_fills += self.outputs
            self.spatial_live[m, y, x] = True
        if not np.isfinite(self.spatial).all():
            raise ValueError("isolated inverse exceeded finite FP32")
        return self.spatial

    def report(self):
        return dict(
            retained_plane_bytes=self.retained_bytes,
            main_planes=6 if self.isolated is None else 7,
            scalar_scale_multiplies=self.scale_multiplies,
            scalar_scale_product_formations=self.scale_formations,
            scale_exception_fallbacks=self.scale_fallbacks,
            vertical_scalar_additions=self.vertical_additions,
            spatial_scalar_additions=self.spatial_additions,
            inverse_scalar_additions=self.vertical_additions + self.spatial_additions,
            scalar_assignments=self.assignments,
            leading_scalar_negations=self.negations,
            scalar_zero_synthesis=self.zero_fills,
            metadata_bytes=sum(
                a.nbytes
                for a in (
                    self.steps,
                    self.weights,
                    self.mode,
                    self.outlier,
                    self.active,
                    self.spatial_live,
                    self.vertical_live,
                    self.isolated_live,
                )
            ),
            scale_scratch_vector_bytes=4 * self.outputs,
            policy_matrix_products=0,
        )
