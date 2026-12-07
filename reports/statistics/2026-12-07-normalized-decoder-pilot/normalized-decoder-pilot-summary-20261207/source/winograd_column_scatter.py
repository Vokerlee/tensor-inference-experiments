"""Known early F2 output transform as a declared sequential FP32 add graph.

Consume already scaled coordinate products in K, column, row order. No matrix
product is used for control. Inverse-before-K is established prior art; this
collector exposes a different FP32 association for current producer-code tests.
"""

import numpy as np


class ColumnScatter:
    def __init__(self, *, groups, windows, outputs):
        if any(type(x) is not int or x < 1 for x in (groups, windows, outputs)):
            raise ValueError("positive groups, windows and output count required")
        self.groups = groups
        self.shape = (windows, outputs)
        self.output = np.empty((*self.shape, 2, 2), np.float32)
        self.vertical = np.empty((2, *self.shape), np.float32)
        self.columns = 0
        self.scalar_additions = 0

    def push(self, group, column, products):
        if (
            (group, column) != divmod(self.columns, 4)
            or group >= self.groups
            or products.dtype != np.float32
            or products.shape != (4, *self.shape)
            or not np.isfinite(products).all()
        ):
            raise ValueError("finite FP32 products in exact K/column sequence required")
        a, b = self.vertical
        np.add(products[0], products[1], out=a)
        np.add(a, products[2], out=a)
        np.subtract(products[1], products[2], out=b)
        np.subtract(b, products[3], out=b)
        additions = 4
        for y, value in enumerate((a, b)):
            if column < 3:
                target = self.output[:, :, y, 0]
                if group == 0 and column == 0:
                    target[:] = value
                else:
                    np.add(target, value, out=target)
                    additions += 1
            if column > 0:
                target = self.output[:, :, y, 1]
                if group == 0 and column == 1:
                    target[:] = value
                else:
                    operation = np.add if column == 1 else np.subtract
                    operation(target, value, out=target)
                    additions += 1
        self.scalar_additions += additions * self.shape[0] * self.shape[1]
        self.columns += 1

    def finish(self):
        if self.columns != 4 * self.groups:
            raise ValueError("all K/column contributions must complete")
        if not np.isfinite(self.output).all():
            raise ValueError("scatter inverse exceeded its finite FP32 contract")
        return self.output


def assemble_tiles(windows):
    if windows.dtype != np.float32 or windows.ndim != 4 or windows.shape[0] % 4:
        raise ValueError("four tile-major FP32 windows per frozen region required")
    regions, outputs = windows.shape[0] // 4, windows.shape[1]
    return (
        windows.reshape(2, 2, regions, outputs, 2, 2)
        .transpose(2, 3, 0, 4, 1, 5)
        .reshape(regions, outputs, 4, 4)
    )
