"""Integer F2 inverse before per-K FP32 scaling, with explicit retained state.

This is the established column inverse graph with a different arithmetic
boundary, not a new convolution algorithm. Six INT32 planes reconstruct one
K group; four distinct FP32 planes retain ordered scaled K contributions.
Wide validation temporaries are instrumentation. Source/weight preparation,
digit reconstruction and product-provider state are outside this collector.
"""

import numpy as np


class CompatibleIntegerStream:
    def __init__(self, *, groups, windows, outputs):
        if (
            any(type(x) is not int or x < 1 for x in (groups, windows, outputs))
            or outputs > 128
        ):
            raise ValueError("positive groups/windows and N<=128 required")
        self.groups, self.windows, self.outputs = groups, windows, outputs
        self.integer = np.empty((windows, outputs, 2, 2), np.int32)
        self.vertical = np.empty((2, windows, outputs), np.int32)
        self.output = np.empty((windows, outputs, 2, 2), np.float32)
        self.exponents = np.empty(windows, np.int16)
        self.steps = np.empty(outputs, np.float32)
        self.group = -1
        self.calls = 0
        self.integer_additions = 0
        self.fp32_additions = 0
        self.converted_values = 0
        self.maximum_prefix = 0

    @property
    def state(self):
        return dict(
            integer_partial_bytes=self.integer.nbytes + self.vertical.nbytes,
            fp32_ordered_sum_bytes=self.output.nbytes,
            current_scale_bytes=self.exponents.nbytes + self.steps.nbytes,
            retired_vector_bytes=4 * self.outputs,
            scalar_control_bytes_not_priced=True,
        )

    def begin_group(self, group, exponents, steps):
        if (
            group != self.group + 1
            or not 0 <= group < self.groups
            or self.calls != group * 16 * self.windows
            or exponents.dtype not in (np.int16, np.int32)
            or exponents.shape != (self.windows,)
            or np.any(exponents < -32768)
            or np.any(exponents > 32767)
            or steps.dtype != np.float32
            or steps.shape != (self.outputs,)
            or not np.isfinite(steps).all()
            or np.any(steps <= 0)
        ):
            raise ValueError("next complete K group and valid current scales required")
        self.exponents[:] = exponents
        self.steps[:] = steps
        self.group = group

    def _combine(self, target, value, *, subtract=False):
        # A checked reference, not a proposed deployed wide ALU.
        result = target.astype(np.int64)
        result += -value.astype(np.int64) if subtract else value.astype(np.int64)
        self.maximum_prefix = max(self.maximum_prefix, int(np.max(np.abs(result))))
        if np.any(result < -(2**31)) or np.any(result > 2**31 - 1):
            raise OverflowError("integer inverse prefix exceeds INT32")
        target[:] = result
        self.integer_additions += self.outputs

    def _retire(self, window, row, column):
        value = self.integer[window, :, row, column].astype(np.float32)
        np.ldexp(value, self.exponents[window], out=value)
        np.multiply(value, self.steps, out=value)
        if not np.isfinite(value).all():
            raise ValueError("scaled K contribution exceeds finite FP32")
        target = self.output[window, :, row, column]
        if self.group == 0:
            target[:] = value
        else:
            np.add(target, value, out=target)
            self.fp32_additions += self.outputs
            if not np.isfinite(target).all():
                raise ValueError("ordered K sum exceeds finite FP32")
        self.converted_values += self.outputs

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
            or any(
                np.shares_memory(value, retained)
                for retained in (self.integer, self.vertical, self.output)
            )
        ):
            raise ValueError(
                "independent INT32 vectors in K/column/row/window order required"
            )
        self.maximum_prefix = max(
            self.maximum_prefix, int(np.max(np.abs(value.astype(np.int64))))
        )
        a, b = self.vertical[:, window]
        if coordinate == 0:
            a[:] = value
        elif coordinate == 1:
            self._combine(a, value)
            b[:] = value
        elif coordinate == 2:
            self._combine(a, value)
            self._combine(b, value, subtract=True)
        else:
            self._combine(b, value, subtract=True)
            for y, row in enumerate((a, b)):
                if column == 0:
                    self.integer[window, :, y, 0] = row
                elif column == 1:
                    self._combine(self.integer[window, :, y, 0], row)
                    self.integer[window, :, y, 1] = row
                elif column == 2:
                    self._combine(self.integer[window, :, y, 0], row)
                    self._combine(self.integer[window, :, y, 1], row, subtract=True)
                    self._retire(window, y, 0)
                else:
                    self._combine(self.integer[window, :, y, 1], row, subtract=True)
                    self._retire(window, y, 1)
        self.calls += 1

    def finish(self):
        if self.calls != self.groups * 16 * self.windows:
            raise ValueError("all K/column/row/window contributions required")
        return self.output


def result_reservation(windows, *, outputs=128, scratch=4096):
    """Conditional result-side reservation; source/ARG/provider costs separate.

    Ten four-byte planes are actually retained by the collector. The matrix
    oracle used by the probe adds one full coordinate plane; a future vector
    provider would replace that plane with one explicitly charged N-vector.
    This is not a minimum-state proof or target port/rate model.
    """
    if (
        any(type(x) is not int or x < 1 for x in (windows, outputs))
        or outputs > 128
        or type(scratch) is not int
        or scratch < 0
    ):
        raise ValueError("positive M/N<=128 and nonnegative scratch required")
    plane = windows * outputs * 4
    return dict(
        integer_partial_bytes=6 * plane,
        fp32_ordered_sum_bytes=4 * plane,
        current_scale_bytes=2 * windows + 4 * outputs,
        vector_provider_result_bytes=10 * plane + 4 * outputs + scratch,
        matrix_oracle_result_bytes=11 * plane + 4 * outputs + scratch,
        raw_scaled_six_plane_result_bytes=6 * plane + 4 * outputs + scratch,
        argument_and_source_storage_not_included=True,
    )
