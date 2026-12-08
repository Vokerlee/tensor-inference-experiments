"""F2 scale-boundary selection on native integer-valued FP32 dot returns.

A symmetric INT8 K256 dot has magnitude <=127**2*256. Every vertical inverse
prefix contains at most three such dots, below2**24; IEEE FP32 additions are
therefore exact without an INT32 conversion. This is a declared arithmetic
contract and established integer-bound argument, not assumed analog behavior.
"""

import numpy as np

from winograd_online_scatter import OnlineColumnScatter, accumulate_horizontal

DOT_LIMIT = 127**2 * 256


class AxisScaledScatter(OnlineColumnScatter):
    def __init__(self, **shape):
        super().__init__(**shape)
        self.group = -1
        self.scale_vectors = 0
        self.source_scale_multiplies = self.weight_scale_multiplies = 0
        self.maximum_unscaled_vertical = 0.0

    def begin_group(
        self, group, source_steps, weight_steps, share, source_active, weight_active
    ):
        if (
            group != self.group + 1
            or self.calls != group * 16 * self.windows
            or group >= self.groups
            or source_steps.dtype != np.float32
            or source_steps.shape != (16, self.windows)
            or weight_steps.dtype != np.float32
            or weight_steps.shape != (16, self.outputs)
            or share.dtype != bool
            or share.shape != (4, self.windows)
            or source_active.dtype != bool
            or source_active.shape != (16, self.windows)
            or weight_active.dtype != bool
            or weight_active.shape != (16,)
        ):
            raise ValueError(
                "next group and matching FP32 steps/current Boolean flags required"
            )
        if any(
            not np.isfinite(a).all() or np.any(a <= 0)
            for a in (source_steps, weight_steps)
        ):
            raise ValueError("positive finite scales required")
        for column in range(4):
            selected = share[column]
            if selected.any():
                alpha = source_steps.reshape(4, 4, self.windows)[:, column, selected]
                beta = weight_steps.reshape(4, 4, self.outputs)[:, column]
                if not np.all(alpha == alpha[:1]) or not np.all(beta == beta[:1]):
                    raise ValueError(
                        "shared inverse requires matching activation AND weight steps along its axis"
                    )
        self.source_steps = source_steps.copy()
        self.weight_steps = weight_steps.copy()
        self.share = share.copy()
        self.source_active = source_active.copy()
        self.weight_active = weight_active.copy()
        self.group = group

    def _active(self, row, column, window):
        plane = 4 * row + column
        return self.source_active[plane, window] and self.weight_active[plane]

    def _scale(self, value, plane, window, active):
        if not active:
            assert not np.any(value)
            return value
        scaled = value * self.source_steps[plane, window]
        scaled = scaled * self.weight_steps[plane]
        if not np.isfinite(scaled).all():
            raise ValueError("scaled output exceeded finite FP32")
        self.scale_vectors += 1
        self.source_scale_multiplies += self.outputs
        self.weight_scale_multiplies += self.outputs
        return scaled

    def _check_push(self, group, column, coordinate, window, value):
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
            or any(np.shares_memory(value, a) for a in (self.vertical, self.spatial))
            or not np.isfinite(value).all()
            or np.any(value != np.rint(value))
            or np.any(np.abs(value) > DOT_LIMIT)
        ):
            raise ValueError(
                "independent bounded integer-valued FP32 dot in K/column/coordinate/window order required"
            )

    def push(self, group, column, coordinate, window, value):
        self._check_push(group, column, coordinate, window, value)
        shared = self.share[column, window]
        current = (
            value
            if shared
            else self._scale(
                value,
                4 * coordinate + column,
                window,
                self._active(coordinate, column, window),
            )
        )
        a, b = self.vertical[:, window]
        if coordinate == 0:
            a[:] = current
        elif coordinate == 1:
            np.add(a, current, out=a)
            b[:] = current
            self.scalar_additions += self.outputs
        elif coordinate == 2:
            np.add(a, current, out=a)
            np.subtract(b, current, out=b)
            self.scalar_additions += 2 * self.outputs
        else:
            np.subtract(b, current, out=b)
            self.scalar_additions += self.outputs
            for row, vertical in enumerate((a, b)):
                if shared:
                    # The bound establishes exact additions; this observation
                    # is offline evidence, not a deployed range scan or guard.
                    self.maximum_unscaled_vertical = max(
                        self.maximum_unscaled_vertical,
                        float(np.abs(vertical).max(initial=0)),
                    )
                    support = range(3) if row == 0 else range(1, 4)
                    active = any(self._active(i, column, window) for i in support)
                    vertical = self._scale(vertical, column, window, active)
                self.scalar_additions += accumulate_horizontal(
                    self.spatial, group, column, window, row, vertical
                )
        self.calls += 1

    def report(self):
        return dict(
            retained_plane_bytes=self.retained_bytes,
            output_scale_vectors=self.scale_vectors,
            source_scale_scalar_multiplies=self.source_scale_multiplies,
            weight_scale_scalar_multiplies=self.weight_scale_multiplies,
            inverse_scalar_additions=self.scalar_additions,
            maximum_observed_unscaled_vertical=self.maximum_unscaled_vertical,
            universal_vertical_integer_bound=3 * DOT_LIMIT,
            metadata_bytes=self.source_steps.nbytes
            + self.weight_steps.nbytes
            + self.share.nbytes
            + self.source_active.nbytes
            + self.weight_active.nbytes,
            policy_matrix_products=0,
            scope="Six FP32 planes, unchanged fixed FP32 array return. Scale counts use source/prepared-weight structural zero gating. IEEE-exact vertical additions require the declared native symmetric INT8 K<=256 dot contract, not arbitrary FP32 or analog products. Full reference metadata is retained; no compact header/streaming frontend/bank implementation implied.",
        )
