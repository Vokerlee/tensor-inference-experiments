"""Deterministic packet directory and allocation/burst bounds, not traffic.

Packets can be tightly adjacent or individually aligned. A directory stores
UINT32 offset/length pairs; the whole allocation is padded to 64 bytes so
declared cold 64-byte reads never extend beyond the saved container.
"""

import struct


HEADER = struct.Struct("<4sIII")
ENTRY = struct.Struct("<II")
MAGIC = b"PST1"


def align(value, boundary):
    return (value + boundary - 1) // boundary * boundary


def encode(packets, *, alignment=1):
    if (
        type(alignment) is not int
        or alignment not in (1, 64)
        or not packets
        or len(packets) > 2**20
        or any(not isinstance(p, bytes) or not p for p in packets)
    ):
        raise ValueError("nonempty byte packets and alignment1/64 required")
    offset = HEADER.size + len(packets) * ENTRY.size
    entries = []
    for packet in packets:
        offset = align(offset, alignment)
        entries.append((offset, len(packet)))
        offset += len(packet)
    size = align(offset, 64)
    if size >= 2**32:
        raise ValueError("stream exceeds UINT32 offsets")
    result = bytearray(size)
    HEADER.pack_into(result, 0, MAGIC, len(packets), alignment, 64)
    for i, ((start, length), packet) in enumerate(zip(entries, packets)):
        ENTRY.pack_into(result, HEADER.size + i * ENTRY.size, start, length)
        result[start : start + length] = packet
    return bytes(result)


def decode(payload):
    if len(payload) < HEADER.size:
        raise ValueError("truncated packet directory")
    magic, count, alignment, allocation = HEADER.unpack_from(payload)
    if (
        magic != MAGIC
        or not count
        or count > 2**20
        or alignment not in (1, 64)
        or allocation != 64
    ):
        raise ValueError("invalid stream header")
    offset = HEADER.size + count * ENTRY.size
    if offset > len(payload):
        raise ValueError("truncated packet entries")
    entries = []
    for i in range(count):
        start, length = ENTRY.unpack_from(payload, HEADER.size + i * ENTRY.size)
        expected = align(offset, alignment)
        if (
            start != expected
            or not length
            or start + length > len(payload)
            or any(payload[offset:start])
        ):
            raise ValueError("noncanonical or overlapping packet entry")
        entries.append((start, length))
        offset = start + length
    if len(payload) != align(offset, 64) or any(payload[offset:]):
        raise ValueError("noncanonical stream tail")
    return [bytes(payload[s : s + n]) for s, n in entries], entries


def read_inventory(payload):
    packets, entries = decode(payload)
    touched = set()
    cold = 0
    for start, length in entries:
        lines = set(range(start // 64, (start + length - 1) // 64 + 1))
        touched.update(lines)
        cold += len(lines) * 64
    directory = HEADER.size + len(packets) * ENTRY.size
    return dict(
        allocation_bytes=len(payload),
        packet_bytes=sum(map(len, packets)),
        directory_bytes=directory,
        padding_bytes=len(payload) - directory - sum(map(len, packets)),
        cold_independent_packet_read_bytes=cold,
        union_packet_read_bytes=len(touched) * 64,
        directory_read_bytes=align(directory, 64),
        union_packet_and_directory_read_bytes=len(
            touched | set(range(align(directory, 64) // 64))
        )
        * 64,
    )
