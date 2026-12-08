"""One local integer plane with completed-role bypass, fixed isolate1 only.

Aggregate only when coordinates 0, 2 and 3 are structurally live. Otherwise
forward ordinary products; the consumer reuses its scale row as pending raw
storage. Every ordinary product is consumed once. No cancellation oracle.
"""

import numpy as np

from axis_scaled_scatter import DOT_LIMIT


class RawScaleAggregate:
    def __init__(self, consumer):
        self.consumer = consumer
        self.prefix = np.empty((consumer.windows, consumer.outputs), np.int32)
        self.packet = np.empty(consumer.outputs, np.int32)
        self.wire = np.empty(consumer.outputs, np.float32)
        self.column = None
        self.array_vectors = self.additions = self.signs = 0
        self.prefix_reads = self.prefix_writes = self.bypasses = 0

    def begin_column(self, column):
        if self.column is not None:
            raise ValueError("complete previous column before reuse")
        self.consumer.begin_column(column)
        self.column, self.coordinate = column, 0
        active = self.consumer.active[column::4]
        self.aggregate = active[[0, 2, 3]].all(axis=0)
        self.alias = active[2] & ~active[0] & ~active[3]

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
            or any(
                np.shares_memory(values, x)
                for x in (self.prefix, self.packet, self.wire)
            )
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
                if not self.aggregate[row]:
                    self.wire[:] = value
                    self.consumer.receive(coordinate, row, self.wire, aggregate=False)
                elif coordinate == 0:
                    self.prefix[row] = value
                    self.prefix_writes += n
                else:
                    self.prefix_reads += n
                    (np.add if coordinate == 2 else np.subtract)(
                        self.prefix[row], value, out=self.packet
                    )
                    self.additions += n
                    if coordinate == 2:
                        np.subtract(np.int32(0), value, out=self.prefix[row])
                        self.signs += n
                        self.prefix_writes += n
                    self.wire[:] = self.packet
                    self.bypasses += 1
                    self.consumer.receive(coordinate, row, self.wire, aggregate=True)
        self.coordinate += 1

    def finish_column(self):
        if self.column is None or self.coordinate != 4:
            raise ValueError("all four coordinate phases required")
        self.consumer.finish_column()
        self.column = None

    def report(self):
        return dict(
            local_prefix_bytes=self.prefix.nbytes,
            local_row_scratch_bytes=self.packet.nbytes + self.wire.nbytes,
            local_metadata_bytes=self.aggregate.nbytes + self.alias.nbytes,
            local_scalar_additions=self.additions,
            local_leading_scalar_negations=self.signs,
            local_prefix_scalar_reads=self.prefix_reads,
            local_prefix_scalar_writes=self.prefix_writes,
            local_ordinary_array_vectors=self.array_vectors,
            local_bypassed_role_vectors=self.bypasses,
        )
