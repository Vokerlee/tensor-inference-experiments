"""Run one 17-packet activation stripe across an explicit byte interface.

One producer visit, 16 later adjacent-address reads and one recovered output.
The remote consumer has no raw input argument. The local variant keeps the
same record on the memory side and needs a final transmission without a read.
The clock, row permutation and availability of the raw store are contracts.
"""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

from activation_replay import stream_plan


ROWS = 17
LANES = 128
LABEL_BYTES = LANES // 2
FLAG_BYTES = LANES // 8
SLOTS = tuple((j, j + 1) for j in range(ROWS - 1))


def label(packet: bytes, offset: int) -> int:
    if len(packet) != LANES:
        raise ValueError("Expected 128 unsigned bytes")
    return sum(((x + offset) // 17) << (4 * j) for j, x in enumerate(packet))


def pack(value: int) -> bytes:
    return value.to_bytes(LABEL_BYTES, "little")


def pair_message(packet: bytes, current: int, marked: int | None) -> bytes:
    """The correction direction follows from the two public offsets."""
    y = label(packet, current)
    if marked is None:
        return pack(y)
    # All lane differences have the same sign and magnitude at most one.
    # Subtracting the smaller packed word never borrows across nibbles.
    delta = abs(label(packet, marked) - y)
    flags = sum(((delta >> (4 * j)) & 1) << j for j in range(LANES))
    return pack(y) + flags.to_bytes(FLAG_BYTES, "little")


def split_message(data: bytes, current: int, marked: int | None) -> tuple[int, int]:
    if len(data) != LABEL_BYTES + (0 if marked is None else FLAG_BYTES):
        raise ValueError("Reply does not match the compiled field size")
    y = int.from_bytes(data[:LABEL_BYTES], "little")
    if marked is None:
        return y, 0
    flags = int.from_bytes(data[LABEL_BYTES:], "little")
    delta = sum(((flags >> j) & 1) << (4 * j) for j in range(LANES))
    return y, y + delta if marked > current else y - delta


@dataclass(frozen=True)
class Group:
    """All writer decisions are fixed by the early group identifier."""

    offsets: tuple[int, ...]
    marks: tuple[int | None, ...]
    addresses: tuple[tuple[int, ...], ...]

    def encode(self, packets: Iterable[bytes]) -> bytes:
        record = 0
        for packet, mark in zip(packets, self.marks, strict=True):
            if mark is not None:
                record ^= label(packet, mark)
        return pack(record)

    def reads(self, offset: int) -> tuple[int, ...]:
        return self.addresses[self.offsets.index(offset)]

    def remote_replies(
        self, offset: int, read: Callable[[int], bytes]
    ) -> Iterator[bytes]:
        for i in self.reads(offset):
            yield pair_message(read(i), offset, self.marks[i])

    def decode(
        self, offset: int, record: bytes, replies: Iterable[bytes]
    ) -> Iterator[tuple[int, bytes]]:
        """Emit packet positions from the program, without wire tags."""
        if len(record) != LABEL_BYTES:
            raise ValueError("Invalid record size")
        pending = int.from_bytes(record, "little")
        for i, data in zip(self.reads(offset), replies, strict=True):
            y, correction = split_message(data, offset, self.marks[i])
            pending ^= correction
            yield i, pack(y)
        yield self.marks.index(offset), pack(pending)

    def local_replies(
        self, offset: int, record: bytes, read: Callable[[int], bytes]
    ) -> Iterator[bytes]:
        """Update the record at the source. The last beat reads no packet."""
        if len(record) != LABEL_BYTES:
            raise ValueError("Invalid record size")
        pending = int.from_bytes(record, "little")
        for i in self.reads(offset):
            packet = read(i)
            mark = self.marks[i]
            if mark is not None:
                pending ^= label(packet, mark)
            yield pack(label(packet, offset))
        yield pack(pending)


def compile_stripe(
    early_bits: int, blocked_prefix: int, late_slots: int
) -> tuple[Group, ...]:
    """Compile each early message without knowing the eventual offset.

    The first blocked_prefix arrivals have no encoder state. Only the last
    late_slots read addresses can depend on the offset within each group.
    """
    if early_bits < 0 or not 0 <= blocked_prefix <= ROWS or not 0 <= late_slots < ROWS:
        raise ValueError("Invalid stripe budget")
    count = ROWS if early_bits >= ROWS.bit_length() else 1 << early_bits
    result = []
    for group_id in range(count):
        offsets = tuple(range(group_id, ROWS, count))
        plan = stream_plan(range(ROWS), SLOTS, len(offsets))
        if plan.obstructed or len(plan.groups) != 1:
            raise ValueError("The calendar cannot attain a single record")
        if plan.cells[blocked_prefix]:
            raise ValueError("The record would start before storage is available")
        common = len(SLOTS) - late_slots
        if len({row[:common] for row in plan.reads}) != 1:
            raise ValueError("Read addresses need the offset too soon")
        if any(None in row for row in plan.reads):
            raise AssertionError("A full stripe must use every slot")
        marks = dict(zip(plan.groups[0], offsets, strict=True))
        addresses = tuple(tuple(int(i) for i in row) for row in plan.reads)
        marking = tuple(marks.get(i) for i in range(ROWS))
        result.append(Group(offsets, marking, addresses))
    return tuple(result)
