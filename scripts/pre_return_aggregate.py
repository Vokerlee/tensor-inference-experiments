"""Two local raw planes before an explicit proposed return-boundary placement.

Consumes ordinary coordinate products without repeating a MAC. Signed aliases
share one actual modeled transfer. Numerical buffers do not prove SRAM ports,
overlap, admission timing or an achieved physical schedule.
"""

import numpy as np

from axis_scaled_scatter import DOT_LIMIT


class RawRoleAggregate:
    def __init__(self, consumer):
        self.consumer = consumer
        self.prefix = np.empty((2, consumer.windows, consumer.outputs), np.int32)
        self.live = np.zeros((2, consumer.windows), bool)
        self.alias = np.zeros(consumer.windows, bool)
        self.column = None
        self.array_vectors = self.additions = self.assignments = self.signs = 0

    def begin_column(self, column):
        if self.column is not None:
            raise ValueError("complete previous local column before reuse")
        self.consumer.begin_column(column)
        self.column, self.coordinate = column, 0
        active = self.consumer.active
        self.alias[:] = active[8 + column] & ~active[column] & ~active[12 + column]
        self.live[:] = False

    def push(self, coordinate, rows, values):
        if (
            self.column is None
            or coordinate != self.coordinate
            or coordinate not in range(4)
        ):
            raise ValueError("ordinary coordinate phases in order required")
        expected = np.flatnonzero(self.consumer.active[4 * coordinate + self.column])
        if (
            rows.dtype.kind not in "iu"
            or not np.array_equal(rows, expected)
            or values.dtype != np.int32
            or values.shape != (len(rows), self.consumer.outputs)
            or np.any(np.abs(values.astype(np.int64)) > DOT_LIMIT)
            or np.shares_memory(values, self.prefix)
        ):
            raise ValueError(
                "complete supported independent integer product rows required"
            )
        n = self.consumer.outputs
        self.array_vectors += len(rows)
        if coordinate == 1:
            self.consumer.isolated(rows, values.astype(np.float32))
        else:
            for row, value in zip(rows, values):
                if coordinate in (0, 2):
                    if self.live[0, row]:
                        self.prefix[0, row] += value
                        self.additions += n
                    else:
                        self.prefix[0, row] = value
                        self.assignments += n
                        self.live[0, row] = True
                if coordinate in (2, 3):
                    if not self.alias[row]:
                        if self.live[1, row]:
                            self.prefix[1, row] -= value
                            self.additions += n
                        else:
                            np.subtract(np.int32(0), value, out=self.prefix[1, row])
                            self.assignments += n
                            self.signs += n
                    self.live[1, row] = True
        self.coordinate += 1

    def finish_column(self):
        if self.column is None or self.coordinate != 4:
            raise ValueError("all four coordinate phases required")
        for row in range(self.consumer.windows):
            packets = []
            if self.live[0, row]:
                routes = ((0, 1), (1, -1)) if self.alias[row] else ((0, 1),)
                packets.append((self.prefix[0, row].astype(np.float32), routes))
            if self.live[1, row] and not self.alias[row]:
                packets.append((self.prefix[1, row].astype(np.float32), ((1, 1),)))
            self.consumer.roles(row, packets)
        self.consumer.finish_column()
        self.column = None

    def report(self):
        return dict(
            local_prefix_bytes=self.prefix.nbytes,
            local_metadata_bytes=self.live.nbytes + self.alias.nbytes,
            local_scalar_additions=self.additions,
            local_scalar_assignments=self.assignments,
            local_leading_scalar_negations=self.signs,
            local_ordinary_array_vectors=self.array_vectors,
        )
