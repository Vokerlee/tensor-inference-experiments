"""F2 integer vertical inverse, then scaled FP32 horizontal/K accumulation.

Retains two INT32 and four FP32 planes. Changes the full-integer collector's
rounding contract; real linearity does not imply bitwise equivalence. Shares
its checked integer arithmetic and group protocol, not its ten-plane allocation.
"""

import numpy as np

from compatible_integer_stream import CompatibleIntegerStream
from vertical_integer_store import Dense
from winograd_online_scatter import accumulate_horizontal


class MixedInverseStream(CompatibleIntegerStream):
    def __init__(
        self, *, groups, windows, outputs, observer=None, storage_factory=Dense
    ):
        if (
            any(type(x) is not int or x < 1 for x in (groups, windows, outputs))
            or outputs > 128
            or (observer is not None and not callable(observer))
            or not callable(storage_factory)
        ):
            raise ValueError(
                "positive groups/windows, N<=128 and optional observer required"
            )
        self.groups, self.windows, self.outputs = groups, windows, outputs
        self.storage = storage_factory(windows, outputs)
        self.output = np.empty((windows, outputs, 2, 2), np.float32)
        self.exponents = np.empty(windows, np.int16)
        self.steps = np.empty(outputs, np.float32)
        self.group = -1
        self.calls = self.integer_additions = self.fp32_additions = 0
        self.converted_values = self.maximum_prefix = 0
        self.observer = observer

    @property
    def vertical(self):
        """Dense compatibility view; packed storage has no full INT32 plane."""
        return self.storage.values

    @property
    def state(self):
        return dict(
            integer_partial_bytes=self.storage.retained_bytes,
            fp32_ordered_sum_bytes=self.output.nbytes,
            current_scale_bytes=self.exponents.nbytes + self.steps.nbytes,
            retired_vector_bytes=4 * self.outputs,
            scalar_control_bytes_not_priced=True,
        )

    def _observe(self, vector):
        if self.observer is not None:
            self.observer(vector)

    def _combine(self, target, value, *, subtract=False):
        super()._combine(target, value, subtract=subtract)
        self._observe(target)

    def push(self, group, column, coordinate, window, value):
        plane, expected_window = divmod(self.calls, self.windows)
        group_column, expected_coordinate = divmod(plane, 4)
        expected_group, expected_column = divmod(group_column, 4)
        if (
            (group, column, coordinate, window)
            != (expected_group, expected_column, expected_coordinate, expected_window)
            or group != self.group
            or group >= self.groups
            or value.dtype != np.int32
            or value.shape != (self.outputs,)
            or self.storage.overlaps(value)
            or np.shares_memory(value, self.output)
        ):
            raise ValueError(
                "independent INT32 vectors in K/column/coordinate/window order required"
            )
        self.maximum_prefix = max(
            self.maximum_prefix, int(np.max(np.abs(value.astype(np.int64))))
        )
        if coordinate == 0:
            self.storage.write(0, window, value)
            self._observe(value)
        elif coordinate == 1:
            a = self.storage.read(0, window)
            self._combine(a, value)
            self.storage.write(0, window, a)
            self.storage.write(1, window, value)
            self._observe(value)
        elif coordinate == 2:
            a, b = (self.storage.read(p, window) for p in (0, 1))
            self._combine(a, value)
            self._combine(b, value, subtract=True)
            self.storage.write(0, window, a)
            self.storage.write(1, window, b)
        else:
            a, b = (self.storage.read(p, window) for p in (0, 1))
            self._combine(b, value, subtract=True)
            # b feeds retirement immediately and is overwritten in the next
            # column/group; neither dense nor packed state needs this writeback.
            for row, integer in enumerate((a, b)):
                scaled = integer.astype(np.float32)
                np.ldexp(scaled, self.exponents[window], out=scaled)
                np.multiply(scaled, self.steps, out=scaled)
                if not np.isfinite(scaled).all():
                    raise ValueError("scaled vertical inverse exceeds finite FP32")
                self.converted_values += self.outputs
                self.fp32_additions += accumulate_horizontal(
                    self.output, group, column, window, row, scaled
                )
        self.calls += 1

    def finish(self):
        result = super().finish()
        if not np.isfinite(result).all():
            raise ValueError("mixed inverse exceeded finite FP32")
        return result
