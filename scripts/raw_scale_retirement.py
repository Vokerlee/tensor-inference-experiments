"""One typed raw/scale cache and four spatial planes, fixed isolate1 only.

Each cache row holds a pending raw product OR a formed scale. This is a
numerical lifetime proof, not an overlapped SRAM/VPU schedule. The earlier
pair retirement supplies the same exceptional-scale and spatial arithmetic.
"""

import numpy as np

from axis_scaled_scatter import DOT_LIMIT
from pre_return_retirement import RoleRetirement

EMPTY, RAW0, RAW2, SIGMA, SEQUENTIAL, DONE = range(6)


class RawScaleRetirement(RoleRetirement):
    def __init__(self, **shape):
        super().__init__(**shape)
        self.cache = np.empty((self.windows, self.outputs), np.float32)
        self.tags = np.zeros(self.windows, np.uint8)
        self.seen = np.zeros(self.windows, np.uint8)
        self.cache_raw_reads = self.cache_raw_writes = 0
        self.cache_scale_reads = self.cache_scale_writes = 0
        self.raw_additions = self.raw_signs = 0

    def begin_column(self, column):
        super().begin_column(column)
        self.tags[:] = EMPTY
        self.seen[:] = 0

    def _pending(self, row, value, tag):
        self.cache[row] = value
        self.tags[row] = tag
        self.cache_raw_writes += self.outputs

    def _pair(self, row, first, second):
        present = np.array([first is not None, second is not None])
        for role, value in enumerate((first, second)):
            if value is not None:
                self.pair[role] = value
                self.scratch_assignments += self.outputs
        self._scale_roles(row, present)
        self.tags[row] = DONE

    def _scaled(self, row, role, value, formed_scale=None):
        current = self.pair[0]
        current[:] = value
        self.scratch_assignments += self.outputs
        with np.errstate(over="ignore", under="ignore"):
            if self.tags[row] == SIGMA:
                current *= self.cache[row] if formed_scale is None else formed_scale
                self.cache_scale_reads += self.outputs if formed_scale is None else 0
                self.scale_multiplies += self.outputs
            else:
                current *= self.steps[self.column, row]
                current *= self.weights[self.column]
                self.scale_multiplies += 2 * self.outputs
        if not np.isfinite(current).all():
            raise ValueError("role scaling exceeded finite FP32")
        self._spatial(row, role, current)

    def receive(self, coordinate, row, value, *, aggregate):
        j = self.column
        if (
            j is None
            or coordinate not in (0, 2, 3)
            or row not in range(self.windows)
            or not self.active[4 * coordinate + j, row]
            or self.seen[row] & (1 << coordinate)
            or (coordinate >= 2 and not self.isolated_done)
        ):
            raise ValueError(
                "unique supported ordered common-coordinate return required"
            )
        support = self.active[j::4, row]
        admitted = bool(support[[0, 2, 3]].all())
        if aggregate != admitted or (aggregate and coordinate == 0):
            raise ValueError("aggregation requires all three remaining coordinates")
        self._value(value, 2 * DOT_LIMIT if aggregate else DOT_LIMIT)
        self.returns += 1
        self.seen[row] |= 1 << coordinate
        if aggregate:
            if coordinate == 2:
                if self.tags[row] != EMPTY:
                    raise ValueError("first aggregated role requires an empty cache")
                with np.errstate(over="ignore", under="ignore"):
                    np.multiply(self.steps[j, row], self.weights[j], out=self.sigma)
                self.cache[row] = self.sigma
                self.scale_formations += self.outputs
                self.scale_multiplies += self.outputs
                self.cache_scale_writes += self.outputs
                shared = bool(
                    np.isfinite(self.cache[row]).all() and np.all(self.cache[row] > 0)
                )
                self.tags[row] = SIGMA if shared else SEQUENTIAL
                self.fallbacks += int(not shared)
                # Forward from the counted N-element scale scratch.
                self._scaled(row, 0, value, formed_scale=self.sigma)
            else:
                if self.tags[row] not in (SIGMA, SEQUENTIAL):
                    raise ValueError("second role requires a completed first role")
                self._scaled(row, 1, value)
                self.tags[row] = DONE
            return
        if coordinate == 0:
            if self.tags[row] != EMPTY:
                raise ValueError("first ordinary coordinate requires an empty cache")
            self._pending(row, value, RAW0)
        elif coordinate == 2:
            if support[0]:
                if self.tags[row] != RAW0:
                    raise ValueError("pending P0 required")
                self.cache_raw_reads += self.outputs
                np.add(self.cache[row], value, out=self.pair[0])
                self.raw_additions += self.outputs
                np.subtract(np.float32(0), value, out=self.pair[1])
                self.signs += self.outputs
                self.raw_signs += self.outputs
                self._pair(row, self.pair[0], self.pair[1])
            elif support[3]:
                self._pending(row, value, RAW2)
            else:
                np.subtract(np.float32(0), value, out=self.pair[1])
                self.signs += self.outputs
                self.raw_signs += self.outputs
                self._pair(row, value, self.pair[1])
        else:
            if support[0] or support[2]:
                expected = RAW0 if support[0] else RAW2
                if self.tags[row] != expected:
                    raise ValueError("pending raw coordinate required")
                self.cache_raw_reads += self.outputs
                self.pair[0] = self.cache[row]
                if support[2]:
                    np.subtract(np.float32(0), self.pair[0], out=self.pair[1])
                    np.subtract(self.pair[1], value, out=self.pair[1])
                    self.raw_additions += self.outputs
                else:
                    np.subtract(np.float32(0), value, out=self.pair[1])
                self.signs += self.outputs
                self.raw_signs += self.outputs
                self._pair(row, self.pair[0], self.pair[1])
            else:
                np.subtract(np.float32(0), value, out=self.pair[1])
                self.signs += self.outputs
                self.raw_signs += self.outputs
                self._pair(row, None, self.pair[1])

    def finish_column(self):
        if self.column is None or not self.isolated_done:
            raise ValueError("complete ordinary phases required")
        j = self.column
        for row in range(self.windows):
            support = self.active[j::4, row]
            expected = sum(int(support[c]) << c for c in (0, 2, 3))
            if support[[0, 2, 3]].all():
                expected &= ~1  # P0 is retained locally, with no transfer.
            if self.seen[row] != expected:
                raise ValueError("all declared common-coordinate returns required")
            if self.tags[row] == RAW0 and not support[2] and not support[3]:
                self.cache_raw_reads += self.outputs
                self._pair(row, self.cache[row], None)
            if (expected and self.tags[row] != DONE) or (
                not expected and self.tags[row] != EMPTY
            ):
                raise ValueError("unretired cache row")
        self.next_row = self.windows
        super().finish_column()

    def report(self):
        return dict(
            **super().report(),
            consumer_raw_scale_cache_bytes=self.cache.nbytes,
            consumer_cache_metadata_bytes=self.tags.nbytes + self.seen.nbytes,
            cache_raw_scalar_reads=self.cache_raw_reads,
            cache_raw_scalar_writes=self.cache_raw_writes,
            cache_scale_scalar_reads=self.cache_scale_reads,
            cache_scale_scalar_writes=self.cache_scale_writes,
            consumer_raw_scalar_additions=self.raw_additions,
            consumer_raw_scalar_negations=self.raw_signs,
        )
