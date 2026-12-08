"""Vectorized M-row numerical oracle for current inverse-axis scale sharing.

Uses the eager FP32 inverse order already checked against known-zero pruning.
Batch expressions evaluate unused scalar candidates for software convenience;
reported gated operations describe the declared graph, not host instructions
or hardware cycles. No additional matrix product selects an inverse mode.
"""

import numpy as np

from axis_scaled_scatter import AxisScaledScatter, DOT_LIMIT


class BatchedAxisScatter(AxisScaledScatter):
    def __init__(self, *, precombine=False, **shape):
        super().__init__(**shape)
        if type(precombine) is not bool:
            raise ValueError("explicit precombined scale mode required")
        self.precombine = precombine
        self.reused_scales = self.scale_fallbacks = 0

    def push_column(self, group, column, products):
        if (
            (group, column) != divmod(self.calls // (4 * self.windows), 4)
            or self.group != group
            or group >= self.groups
            or products.dtype != np.float32
            or products.shape != (4, self.windows, self.outputs)
            or any(np.shares_memory(products, a) for a in (self.vertical, self.spatial))
            or not np.isfinite(products).all()
            or np.any(products != np.rint(products))
            or np.any(np.abs(products) > DOT_LIMIT)
        ):
            raise ValueError(
                "bounded independent4/M/N integer-valued FP32 products in K/j order required"
            )
        planes = np.arange(4) * 4 + column
        active = self.source_active[planes] & self.weight_active[planes, None]
        if np.any(products[~active]):
            raise ValueError("known-zero support disagrees with product")
        selected = self.share[column]
        with np.errstate(over="ignore", under="ignore"):
            scaled = products * self.source_steps[planes, :, None]
            scaled = scaled * self.weight_steps[planes, None, :]
        current = np.where(selected[None, :, None], products, scaled)
        if not np.isfinite(current).all():
            raise ValueError("selected early scale exceeded finite FP32")
        a, b = self.vertical
        np.add(current[0], current[1], out=a)
        np.add(a, current[2], out=a)
        np.subtract(current[1], current[2], out=b)
        np.subtract(b, current[3], out=b)
        self.scalar_additions += 4 * self.windows * self.outputs
        support = np.stack((active[:3].any(0), active[1:].any(0)))
        scales = int(active[:, ~selected].sum() + support[:, selected].sum())
        self.scale_vectors += scales
        self.source_scale_multiplies += scales * self.outputs
        self.weight_scale_multiplies += scales * self.outputs
        eligible = (
            np.flatnonzero(selected & support.all(0))
            if self.precombine
            else np.empty(0, np.int64)
        )
        combined = np.empty((0, self.outputs), np.float32)
        if len(eligible):
            with np.errstate(over="ignore", under="ignore"):
                combined = (
                    self.source_steps[column, eligible, None]
                    * self.weight_steps[column, None, :]
                )
            valid = np.isfinite(combined).all(1) & (combined > 0).all(1)
            self.scale_fallbacks += int((~valid).sum())
            self.source_scale_multiplies += (
                int((~valid).sum()) - int(valid.sum())
            ) * self.outputs
            self.reused_scales += int(valid.sum())
            eligible, combined = eligible[valid], combined[valid]
        for row, vertical in enumerate((a, b)):
            if selected.any():
                self.maximum_unscaled_vertical = max(
                    self.maximum_unscaled_vertical,
                    float(np.abs(vertical[selected]).max(initial=0)),
                )
            with np.errstate(over="ignore", under="ignore"):
                late = vertical * self.source_steps[column, :, None]
                late = late * self.weight_steps[column, None, :]
                if len(eligible):
                    late[eligible] = vertical[eligible] * combined
            value = np.where(selected[:, None], late, vertical)
            if not np.isfinite(value).all():
                raise ValueError("selected late scale exceeded finite FP32")
            for x in range(2):
                if (x == 0 and column == 3) or (x == 1 and column == 0):
                    continue
                target = self.spatial[:, :, row, x]
                if group == 0 and column == (0 if x == 0 else 1):
                    target[:] = value
                else:
                    operation = np.subtract if x == 1 and column >= 2 else np.add
                    operation(target, value, out=target)
                    self.scalar_additions += self.windows * self.outputs
        self.calls += 4 * self.windows

    def finish(self):
        if (
            self.calls != self.groups * 16 * self.windows
            or not np.isfinite(self.spatial).all()
        ):
            raise ValueError("all finite K/column results required")
        return self.spatial

    def report(self):
        return dict(
            **super().report(),
            reused_scale_vectors=self.reused_scales,
            scale_exception_fallbacks=self.scale_fallbacks,
            batch_scope="Vectorized eager inverse; batch scale matrices and unused scalar candidates are software workspace. No physical buffer/schedule claim. Conditional combine needs at most oneN scale vector on a vector receiver; numerical batch implementation materializes more.",
        )
