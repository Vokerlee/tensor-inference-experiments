"""Six-plane retirement of coordinate or packed integer inverse-role returns.

Compatible raw role prefixes remain exact integer-valued FP32 before the same
scale/scatter boundaries as IsolatedAxisScatter. Source-mode0 coordinates retain
their original order. This reference tracks semantic state, not bank timing.
"""

import numpy as np

from axis_scaled_scatter import DOT_LIMIT
from isolated_axis_scatter import IsolatedAxisScatter, ROLES


class PackedInverseScatter(IsolatedAxisScatter):
    def __init__(self, **shape):
        super().__init__(layout="spatial", **shape)
        self.current_column = None
        self.coordinate_order = np.full(self.windows, -1, np.int8)
        self.return_vectors = self.role_routes = self.coordinate_routes = 0

    def begin_column(self, group, column):
        if (
            self.current_column is not None
            or group != self.group
            or (group, column) != divmod(self.calls // (4 * self.windows), 4)
        ):
            raise ValueError("next complete K/column phase required")
        self.current_column = (group, column)
        self.vertical_live[:] = False
        self.coordinate_order[:] = -1

    def _role(self, row, window, value, sign):
        target = self.vertical[row, window]
        if not self.vertical_live[row, window]:
            self._assign(target, value, sign)
            self.vertical_live[row, window] = True
        else:
            operation = np.add if sign == 1 else np.subtract
            operation(target, value, out=target)
            self.vertical_additions += self.outputs

    def accept(self, rows, values, routes):
        if (
            self.current_column is None
            or rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or len(rows) != len(set(rows.tolist()))
            or np.any(rows < 0)
            or np.any(rows >= self.windows)
            or values.dtype != np.int32
            or values.shape != (len(rows), self.outputs)
            or np.any(np.abs(values.astype(np.int64)) > DOT_LIMIT)
        ):
            raise ValueError(
                "unique bounded rows and native signed-INT8 packet returns required"
            )
        _, column = self.current_column
        self.return_vectors += len(rows)
        for window, integer in zip(rows, values):
            value = integer.astype(np.float32)
            mode = self.mode[column, window]
            outlier = self.outlier[column, window]
            for role, sign in routes:
                if sign not in (-1, 1):
                    raise ValueError("signed destination route required")
                if role.startswith("p"):
                    coordinate = int(role[1:])
                    if coordinate not in range(4) or sign != 1:
                        raise ValueError("ordinary coordinate route required")
                    if not self.active[4 * coordinate + column, window]:
                        raise ValueError(
                            "unpacked route must have live declared support"
                        )
                    if mode == 0:
                        if coordinate <= self.coordinate_order[window]:
                            raise ValueError(
                                "independent-scale coordinates must retain order"
                            )
                        self.coordinate_order[window] = coordinate
                    isolated = mode == 2 and coordinate == outlier
                    if isolated:
                        self._isolated(column, window, value)
                    else:
                        current = (
                            self._early(
                                value,
                                self.steps[4 * coordinate + column, window],
                                self.weights[column],
                            )
                            if mode == 0
                            else value
                        )
                        self._vertical(coordinate, window, current)
                    self.coordinate_routes += 1
                elif role == "isolated":
                    if mode != 2 or sign != 1:
                        raise ValueError("isolated route requires a split scale grid")
                    self._isolated(column, window, value)
                    self.role_routes += 1
                elif role in ("a", "b") and mode:
                    self._role(int(role == "b"), window, value, sign)
                    self.role_routes += 1
                else:
                    raise ValueError("packed roles require compatible source scales")

    def _isolated(self, column, window, value):
        coordinate = self.outlier[column, window]
        scaled = self._early(
            value,
            self.steps[4 * coordinate + column, window],
            self._isolated_weight(column, window),
        )
        for row, coefficients in enumerate(ROLES):
            if coefficients[coordinate]:
                self._spatial(column, window, row, scaled, coefficients[coordinate])

    def finish_column(self):
        if self.current_column is None:
            raise ValueError("an active column is required")
        _, column = self.current_column
        for window in range(self.windows):
            mode = self.mode[column, window]
            outlier = self.outlier[column, window]
            if mode:
                other = next(i for i in range(4) if mode == 1 or i != outlier)
                self._shared(
                    window, self.steps[4 * other + column, window], self.weights[column]
                )
            for row in np.flatnonzero(self.vertical_live[:, window]):
                self._spatial(column, window, row, self.vertical[row, window])
        self.calls += 4 * self.windows
        self.current_column = None

    def report(self):
        return dict(
            super().report(),
            packet_return_vectors=self.return_vectors,
            packed_integer_role_routes=self.role_routes,
            ordinary_coordinate_routes=self.coordinate_routes,
            virtual_source_coordinate_slots=self.calls,
            route_metadata_bytes=self.coordinate_order.nbytes,
        )
