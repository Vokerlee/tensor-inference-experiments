"""Explicit six-plane early and seven-plane K-first F2 row schedules.

Both use two N128 FP32 registers, identical vector load/store helpers and a
context factory called once before all U rows. Counts describe serialized
logical SRAM vector accesses, not bank transactions, target clocks or energy.
Provider scratch is additional; finite/initialization checks are offline work.
"""

from dataclasses import dataclass
import hashlib
import struct

import numpy as np


@dataclass(frozen=True)
class Geometry:
    groups: int
    windows: int
    provider_scratch_bytes: int
    mode: str = "late"
    result_budget_bytes: int = 2 * 1024**2

    def __post_init__(self):
        if (
            any(
                type(v) is not int or v < 1
                for v in (self.groups, self.windows, self.result_budget_bytes)
            )
            or self.windows % 4
            or self.mode not in ("early", "late")
            or type(self.provider_scratch_bytes) is not int
            or self.provider_scratch_bytes < 0
        ):
            raise ValueError(
                "positive groups, complete windows, supported schedule and declared scratch required"
            )
        if self.reserved_bytes > self.result_budget_bytes:
            raise ValueError(
                "result arena, registers and provider scratch exceed budget"
            )

    @property
    def planes(self):
        return 7 if self.mode == "late" else 6

    @property
    def reserved_bytes(self):
        return self.planes * self.windows * 128 * 4 + 1024 + self.provider_scratch_bytes


class RowInverse:
    def __init__(self, geometry):
        self.geometry = geometry
        self.storage = np.empty((geometry.planes, geometry.windows, 128), np.float32)
        self.registers = np.empty((2, 128), np.float32)
        self.initialized = np.zeros((geometry.planes, geometry.windows), bool)
        self.state = "new"
        self.reads = np.zeros(geometry.planes, np.int64)
        self.writes = np.zeros(geometry.planes, np.int64)
        self.trace = hashlib.sha256()
        self.work = dict(
            provider_contexts=0,
            provider_rows=0,
            k_fp32_additions=0,
            inverse_fp32_additions=0,
            external_output_write_bytes=0,
        )

    def _load(self, slot, window, target):
        if not self.initialized[slot, window]:
            raise ValueError("read of an uninitialized result vector")
        target[:] = self.storage[slot, window]
        self.reads[slot] += 1
        self.trace.update(struct.pack("<BII", 0, slot, window))

    def _store(self, slot, window, value):
        self.storage[slot, window] = value
        self.initialized[slot, window] = True
        self.writes[slot] += 1
        self.trace.update(struct.pack("<BII", 1, slot, window))

    def _update(self, slot, window, value, sign=1):
        current = self.registers[0]
        self._load(slot, window, current)
        (np.add if sign == 1 else np.subtract)(current, value, out=current)
        self._store(slot, window, current)

    def _vertical(self, row, window, value):
        if row == 0:
            self._store(4, window, value)
        elif row == 1:
            self._update(4, window, value)
            self._store(5, window, value)
            self.work["inverse_fp32_additions"] += 128
        elif row == 2:
            self._update(4, window, value)
            self._update(5, window, value, -1)
            self.work["inverse_fp32_additions"] += 256
        else:
            self._update(5, window, value, -1)
            self.work["inverse_fp32_additions"] += 128

    def _horizontal(self, column, group):
        value = self.registers[1]
        for y in range(2):
            for window in range(self.geometry.windows):
                self._load(4 + y, window, value)
                if column < 3:
                    if group == column == 0:
                        self._store(2 * y, window, value)
                    else:
                        self._update(2 * y, window, value)
                        self.work["inverse_fp32_additions"] += 128
                if column > 0:
                    if group == 0 and column == 1:
                        self._store(2 * y + 1, window, value)
                    else:
                        self._update(2 * y + 1, window, value, 1 if column == 1 else -1)
                        self.work["inverse_fp32_additions"] += 128

    def _rows(self, factory, row, column, group, last):
        writer = factory(row, column, group)
        if not callable(writer):
            raise ValueError("context factory must return an in-place row provider")
        self.work["provider_contexts"] += 1
        current, value = self.registers
        for window in range(self.geometry.windows):
            current.fill(np.nan)
            writer(window, current)
            if not np.isfinite(current).all():
                raise ValueError("provider must fill a finite N128 FP32 row")
            self.work["provider_rows"] += 1
            if self.geometry.mode == "early":
                value[:] = current
            elif not last:
                if group == 0:
                    self._store(6, window, current)
                else:
                    self._load(6, window, value)
                    np.add(value, current, out=value)
                    self._store(6, window, value)
                    self.work["k_fp32_additions"] += 128
                continue
            elif group:
                self._load(6, window, value)
                np.add(value, current, out=value)
                self.work["k_fp32_additions"] += 128
            else:
                value[:] = current
            self._vertical(row, window, value)
        # Release captured weights before requesting the next bank, not after
        # its factory has allocated another complete context.
        del writer

    def consume(self, factory):
        if self.state != "new" or not callable(factory):
            raise ValueError("new collector and callable context factory required")
        self.state = "running"
        try:
            if self.geometry.mode == "early":
                for group in range(self.geometry.groups):
                    for column in range(4):
                        for row in range(4):
                            self._rows(factory, row, column, group, True)
                        self._horizontal(column, group)
            else:
                for column in range(4):
                    for row in range(4):
                        for group in range(self.geometry.groups):
                            self._rows(
                                factory,
                                row,
                                column,
                                group,
                                group == self.geometry.groups - 1,
                            )
                    self._horizontal(column, 0)
            if (
                not self.initialized[:4].all()
                or not np.isfinite(self.storage[:4]).all()
            ):
                raise ValueError("incomplete or nonfinite spatial result")
        except Exception:
            self.state = "failed"
            raise
        self.state = "ready"

    def commit(self, sink):
        if self.state != "ready" or not callable(sink):
            raise ValueError("completed provider rows and an output sink required")
        current = self.registers[0]
        try:
            for y in range(2):
                for x in range(2):
                    for window in range(self.geometry.windows):
                        self._load(2 * y + x, window, current)
                        view = current.view()
                        view.setflags(write=False)
                        sink(y, x, window, view)
                        self.work["external_output_write_bytes"] += 512
        except Exception:
            self.state = "failed"
            raise
        self.state = "complete"

    def summary(self):
        return dict(
            state=self.state,
            mode=self.geometry.mode,
            collector_planes=self.geometry.planes,
            collector_arena_bytes=self.storage.nbytes,
            register_bytes=self.registers.nbytes,
            declared_provider_scratch_bytes=self.geometry.provider_scratch_bytes,
            result_reserved_bytes=self.geometry.reserved_bytes,
            result_vector_reads=int(self.reads.sum()),
            result_vector_writes=int(self.writes.sum()),
            per_plane_vector_reads=self.reads.tolist(),
            per_plane_vector_writes=self.writes.tolist(),
            result_access_trace_sha256=self.trace.hexdigest(),
            **self.work
        )
