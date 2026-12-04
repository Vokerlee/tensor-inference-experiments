"""Byte-preserving write-back record-cache oracle with charged line transfers.

Read allocation is conservative even on an initial write. Dirty eviction and
explicit flush write a whole line. Discarding dirty state is allowed only
after the caller has established that every cached value is dead. This is
not a synthesized cache, SRAM-port scheduler or energy model.
"""

from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class Line:
    data: bytearray
    dirty: bool = False


class RecordCache:
    def __init__(self, records, *, record_bytes=16, line_bytes=512, lines=1):
        if (
            any(
                type(value) is not int or value <= 0
                for value in (records, record_bytes, line_bytes, lines)
            )
            or line_bytes % record_bytes
            or ((records * record_bytes + line_bytes - 1) // line_bytes) * line_bytes
            > 64 * 1024 * 1024
        ):
            raise ValueError("positive bounded aligned cache geometry required")
        self.records = records
        self.record_bytes = record_bytes
        self.line_bytes = line_bytes
        self.lines = lines
        size = ((records * record_bytes + line_bytes - 1) // line_bytes) * line_bytes
        self.memory = bytearray(size)
        self.cache = OrderedDict()
        self.accesses = 0
        # (logical access ordinal, 0=read/1=write, backing line index).
        self.transfers = []

    def _writeback(self, index, line):
        if line.dirty:
            start = index * self.line_bytes
            self.memory[start : start + self.line_bytes] = line.data
            self.transfers.append((self.accesses, 1, index))

    def _access(self, record):
        if type(record) is not int or not 0 <= record < self.records:
            raise ValueError("record outside allocated metadata")
        self.accesses += 1
        address = record * self.record_bytes
        index, offset = divmod(address, self.line_bytes)
        if index in self.cache:
            line = self.cache.pop(index)
        else:
            if len(self.cache) == self.lines:
                victim, old = self.cache.popitem(last=False)
                self._writeback(victim, old)
            start = index * self.line_bytes
            line = Line(bytearray(self.memory[start : start + self.line_bytes]))
            self.transfers.append((self.accesses, 0, index))
        self.cache[index] = line
        return line, offset

    def read(self, record):
        line, offset = self._access(record)
        return bytes(line.data[offset : offset + self.record_bytes])

    def write(self, record, value):
        if not isinstance(value, bytes) or len(value) != self.record_bytes:
            raise ValueError("one exact record of bytes required")
        line, offset = self._access(record)
        line.data[offset : offset + self.record_bytes] = value
        line.dirty = True

    def flush(self):
        """Persist dirty data and invalidate all lines, e.g. on owner switch."""
        for index, line in self.cache.items():
            self._writeback(index, line)
        self.cache.clear()

    def discard_dead(self):
        """Invalidate without writeback; valid only when future reads are absent."""
        self.cache.clear()

    def counts(self):
        reads = sum(operation == 0 for _, operation, _ in self.transfers)
        writes = len(self.transfers) - reads
        return dict(
            read_transactions=reads,
            write_transactions=writes,
            transfer_bytes=(reads + writes) * self.line_bytes,
            backing_reserved_bytes=len(self.memory),
            cache_data_bytes=self.lines * self.line_bytes,
            logical_record_accesses=self.accesses,
        )
