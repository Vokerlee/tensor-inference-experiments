"""Known early F2 inverse with one retired FP32 output vector at a time.

Retain two vertical partial planes and four spatial planes. Consume full M-row
weight contexts in K/column/coordinate/window order; no row-wise weight switching
is introduced. This is a semantic buffer/arithmetic reference, not bank timing.
"""

import numpy as np


def accumulate_horizontal(spatial, group, column, window, row, value):
    """One scaled vertical result; preserve the historical FP32 addition order.

    Caller validates stream order, shape and ownership. Return the number of
    scalar additions, excluding assignments and vertical arithmetic.
    """
    additions = 0
    if column < 3:
        target = spatial[window, :, row, 0]
        if group == column == 0:
            target[:] = value
        else:
            np.add(target, value, out=target)
            additions += value.size
    if column > 0:
        target = spatial[window, :, row, 1]
        if group == 0 and column == 1:
            target[:] = value
        else:
            operation = np.add if column == 1 else np.subtract
            operation(target, value, out=target)
            additions += value.size
    return additions


class OnlineColumnScatter:
    def __init__(self, *, groups, windows, outputs):
        if (
            any(type(x) is not int or x < 1 for x in (groups, windows, outputs))
            or outputs > 128
        ):
            raise ValueError("positive groups/windows and N<=128 output panel required")
        self.groups, self.windows, self.outputs = groups, windows, outputs
        self.spatial = np.empty((windows, outputs, 2, 2), np.float32)
        self.vertical = np.empty((2, windows, outputs), np.float32)
        self.calls = 0
        self.scalar_additions = 0

    @property
    def retained_bytes(self):
        return self.spatial.nbytes + self.vertical.nbytes

    def push(self, group, column, coordinate, window, value):
        plane, expected_window = divmod(self.calls, self.windows)
        group_column, expected_coordinate = divmod(plane, 4)
        expected_group, expected_column = divmod(group_column, 4)
        if (
            (group, column, coordinate, window)
            != (expected_group, expected_column, expected_coordinate, expected_window)
            or group >= self.groups
            or value.dtype != np.float32
            or value.shape != (self.outputs,)
            or not np.isfinite(value).all()
            or np.shares_memory(value, self.spatial)
            or np.shares_memory(value, self.vertical)
        ):
            raise ValueError(
                "independent finite FP32 vectors in K/column/coordinate/window order required"
            )
        a, b = self.vertical[:, window]
        if coordinate == 0:
            a[:] = value
        elif coordinate == 1:
            np.add(a, value, out=a)
            b[:] = value
            self.scalar_additions += self.outputs
        elif coordinate == 2:
            np.add(a, value, out=a)
            np.subtract(b, value, out=b)
            self.scalar_additions += 2 * self.outputs
        else:
            np.subtract(b, value, out=b)
            self.scalar_additions += self.outputs
            for y, row in enumerate((a, b)):
                self.scalar_additions += accumulate_horizontal(
                    self.spatial, group, column, window, y, row
                )
        self.calls += 1

    def finish(self):
        if self.calls != self.groups * 16 * self.windows:
            raise ValueError("all K/column/coordinate/window contributions required")
        # Offline finite-domain check in bounded rows, not another full plane.
        for row in self.spatial.reshape(-1, 4):
            if not np.isfinite(row).all():
                raise ValueError("online inverse exceeded finite FP32 contract")
        return self.spatial
