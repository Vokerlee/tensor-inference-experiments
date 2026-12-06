"""Exact separable integer columns retained across four receiving contexts.

This applies the established separable F2 transform to the existing common-grid
producer representation. It trades a4*M*K I16 column cache for fewer alignment
reads/additions. Weight-context order is unchanged; no matrix product selects
precision. Source gathering/physical cache ports remain implementation duties.
"""

import numpy as np

from array_evidence_audit import array_identity
from producer_coordinate_stream import CoordinateRow, align, normalize_digits, validate
from raw_winograd_column_cache import HORIZONTAL, VERTICAL


class ColumnRows:
    def __init__(self, codes, exponents, headers):
        channels = headers.live_channels
        validate(codes, exponents, channels)
        if (
            headers.common_exponents.dtype != np.int16
            or headers.common_exponents.shape != (len(codes),)
        ):
            raise ValueError("one bounded common header per source window required")
        self.codes, self.exponents, self.headers = codes, exponents, headers
        self.column = np.empty((len(codes), 4, channels), np.int16)
        self.scratch = np.empty(channels, np.int16)
        self.digits = np.empty((2, channels), np.int8)
        self.borrowed = self.digits.view()
        self.borrowed.flags.writeable = False
        self.position = 0
        self.busy = False
        self.failed = False
        self.records = []
        self.work = dict(
            transform_scalar_additions=0,
            alignment_source_value_reads=0,
            column_i16_writes=0,
            column_i16_reads=0,
            columns_prepared=0,
        )

    @property
    def retained_bytes(self):
        return self.column.nbytes

    def _prepare(self, column):
        c0, c1, plus = HORIZONTAL[column]
        m, _, k = self.column.shape
        for row in range(m):
            common = int(self.headers.common_exponents[row])
            for r in range(4):
                for channel in range(k):
                    left = align(
                        self.codes[row, channel, r, c0],
                        int(self.exponents[row, channel // 128, r, c0]),
                        common,
                    )
                    right = align(
                        self.codes[row, channel, r, c1],
                        int(self.exponents[row, channel // 128, r, c1]),
                        common,
                    )
                    value = left + right if plus else left - right
                    assert abs(value) <= 16256
                    self.column[row, r, channel] = value
        self.work["transform_scalar_additions"] += 4 * m * k
        self.work["alignment_source_value_reads"] += 8 * m * k
        self.work["column_i16_writes"] += 4 * m * k
        self.work["columns_prepared"] += 1
        # Offline fingerprint/range evidence, never used to choose runtime work.
        self.records.append(
            dict(
                column=column,
                values=array_identity(self.column),
                maximum_absolute_value=int(np.abs(self.column).max()),
            )
        )

    def rows(self, coordinate, column):
        """Borrow one digit row; finish both views before advancing.

        Caller keeps source codes/metadata unchanged for this provider lifetime.
        Every iterator must be fully consumed in column/coordinate order. Partial
        consumption invalidates the provider rather than reusing uncertain state.
        """
        if (
            self.failed
            or self.busy
            or self.position >= 16
            or type(coordinate) is not int
            or type(column) is not int
            or (column, coordinate) != divmod(self.position, 4)
        ):
            raise ValueError("complete column/coordinate/window order required")
        self.busy = True
        complete = False
        try:
            if coordinate == 0:
                self._prepare(column)
            r0, r1, add = VERTICAL[coordinate]
            for row in range(len(self.column)):
                for k in range(len(self.scratch)):
                    left, right = map(
                        int, (self.column[row, r0, k], self.column[row, r1, k])
                    )
                    value = left + right if add else left - right
                    assert abs(value) <= 32512
                    self.scratch[k] = value
                self.work["transform_scalar_additions"] += len(self.scratch)
                self.work["column_i16_reads"] += 2 * len(self.scratch)
                exponent, presence = normalize_digits(
                    self.scratch, int(self.headers.common_exponents[row]), self.digits
                )
                yield CoordinateRow(
                    row,
                    self.borrowed[0],
                    self.borrowed[1],
                    exponent,
                    presence,
                    self.scratch.nbytes,
                    self.digits.nbytes,
                )
            complete = True
        finally:
            self.busy = False
            if complete:
                self.position += 1
            else:
                self.failed = True

    def finish(self):
        if self.failed or self.busy or self.position != 16:
            raise ValueError("all16 receiving contexts must drain before column reuse")
        return dict(self.work)
