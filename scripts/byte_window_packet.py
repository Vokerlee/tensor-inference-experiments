"""Lossless byte-window packets for source-storage/transaction experiments.

This is an executable wire-format prototype, not target ISA or an implemented
hardware formatter. Rows retain LOW and an exact bitmap/index representation
of HIGH. Source grids/scales/offsets are unchanged; producer/consumer placement
and decoding throughput require separate validation. Packets stay in memory.
"""

from dataclasses import dataclass
import struct

import numpy as np

from byte_window_selection import anchors
from integer_bitstream import pack, unpack

CONTEXT = struct.Struct("<4sHH")
ROW = struct.Struct("<fHBB")
RAW_ROW = struct.Struct("<fH")
OFFSET = struct.Struct("<f")
BITMAP = 128


@dataclass(frozen=True)
class Packet:
    payload: bytes
    row_bytes: tuple[int, ...]
    statistics: dict


@dataclass(frozen=True)
class Decoded:
    codes: np.ndarray
    zero_point: np.ndarray
    steps: np.ndarray
    offset: np.ndarray | None


def alignment_check(alignment):
    if (
        type(alignment) is not int
        or not 1 <= alignment <= 256
        or alignment & (alignment - 1)
    ):
        raise ValueError("external row alignment must be a power of two1..256")


def assemble(records, shape, magic, stats, alignment):
    """Materialize all padding; alignment is an external transport contract."""
    alignment_check(alignment)
    header = CONTEXT.pack(magic, *shape)
    output = bytearray(header)
    output.extend(b"\0" * (-len(output) % alignment))
    lengths = []
    for record in records:
        padded = len(record) + (-len(record) % alignment)
        output.extend(record)
        output.extend(b"\0" * (padded - len(record)))
        lengths.append(padded)
    stats["padding_bytes"] = len(output) - CONTEXT.size - sum(map(len, records))
    return Packet(bytes(output), tuple(lengths), stats)


def reframe(packet, row_alignment):
    """Change external alignment without repeating source classification."""
    if packet.statistics["padding_bytes"]:
        raise ValueError("a compact original packet is required for reframing")
    magic, m, k = CONTEXT.unpack_from(packet.payload)
    records, cursor = [], CONTEXT.size
    for size in packet.row_bytes:
        records.append(packet.payload[cursor : cursor + size])
        cursor += size
    assert cursor == len(packet.payload)
    return assemble(records, (m, k), magic, packet.statistics.copy(), row_alignment)


def validate(codes, zero_point, steps, offset):
    if (
        codes.dtype != np.int32
        or codes.ndim != 2
        or not 1 <= codes.shape[0] <= 128
        or not 1 <= codes.shape[1] <= 256
        or np.any((codes < 0) | (codes > 511))
        or zero_point.shape != (len(codes),)
        or not np.issubdtype(zero_point.dtype, np.integer)
        or np.any((zero_point < 0) | (zero_point > 511))
        or steps.dtype != np.float32
        or steps.shape != (len(codes),)
        or not np.isfinite(steps).all()
        or np.any(steps <= 0)
        or (
            offset is not None
            and (
                offset.dtype != np.float32
                or offset.shape != steps.shape
                or not np.isfinite(offset).all()
            )
        )
    ):
        raise ValueError(
            "unsigned9 M1..128/K1..256 codes/zero points, positive FP32 scales and optional FP32 offsets required"
        )


def encode_uniform(codes, zero_point, steps, *, offset=None, row_alignment=1):
    """Strong packed9 storage baseline without window/count header fields."""
    validate(codes, zero_point, steps, offset)
    records = []
    for row in range(len(codes)):
        header = RAW_ROW.pack(float(steps[row]), int(zero_point[row]))
        if offset is not None:
            header += OFFSET.pack(float(offset[row]))
        records.append(header + pack(codes[row], 9))
    return assemble(
        records,
        codes.shape,
        b"U9F1" if offset is not None else b"U9I1",
        dict(
            context_bytes=CONTEXT.size,
            row_header_bytes=len(codes)
            * (RAW_ROW.size + (OFFSET.size if offset is not None else 0)),
            code_bytes=len(codes) * ((9 * codes.shape[1] + 7) // 8),
        ),
        row_alignment,
    )


def encode(codes, zero_point, steps, *, limit, family, offset=None, row_alignment=1):
    validate(codes, zero_point, steps, offset)
    anchor, modes, degrees = anchors(
        codes, zero_point, limit=limit, family=family, floating=offset is not None
    )
    shifted = codes - anchor[:, None]
    high = ((shifted + 128) // 256).astype(np.int8)
    low = (shifted - 256 * high.astype(np.int32)).astype(np.int8)
    k = codes.shape[1]
    records = []
    stats = dict(
        context_bytes=CONTEXT.size,
        row_header_bytes=0,
        low_bytes=0,
        index_bytes=0,
        bitmap_bytes=0,
        dense_high_rows=0,
        sparse_high_rows=0,
        sparse_weight_rows=0,
        signed_sparse_weight_rows=0,
        sparse_bitmap_source_lanes=0,
        sparse_integer_vector_adds=0,
        nonzero_integer_center_rows=0,
        floating_offset_rows=0,
    )
    for row, (mode, degree) in enumerate(zip(modes, degrees, strict=True)):
        mode, degree = int(mode), int(degree)
        flags, count, high_payload = mode, degree, b""
        dense = degree > limit
        if dense:
            assert mode == 0  # Alternatives never replace a dense fallback.
            flags, count = BITMAP, 0
            high_payload = pack(high[row].astype(np.uint32), 1)
        elif degree:
            indices = np.flatnonzero(high[row]).astype(np.uint32)
            signs = high[row, indices] < 0
            index_width, bitmap_width = (8, 1) if mode < 2 else (9, 2)
            words = indices | (signs.astype(np.uint32) << 8) if mode >= 2 else indices
            indexed = pack(words, index_width)
            # A bitmap is a strong representation comparator even for a sparse
            # compute route. Its scan/index-generation work remains explicit.
            digits = (
                np.where(high[row] < 0, 2, high[row]).astype(np.uint32)
                if mode >= 2
                else (high[row] != 0).astype(np.uint32)
            )
            bitmap = pack(digits, bitmap_width)
            if len(bitmap) < len(indexed):
                flags |= BITMAP
                high_payload = bitmap
                stats["sparse_bitmap_source_lanes"] += k
            else:
                high_payload = indexed
        header = ROW.pack(float(steps[row]), int(zero_point[row]), flags, count)
        if offset is not None:
            header += OFFSET.pack(float(offset[row]))
        record = header + low[row].tobytes() + high_payload
        records.append(record)
        stats["row_header_bytes"] += len(header)
        stats["low_bytes"] += k
        stats["bitmap_bytes" if flags & BITMAP else "index_bytes"] += len(high_payload)
        stats["dense_high_rows"] += int(dense)
        stats["sparse_high_rows"] += int(0 < degree <= limit)
        stats["sparse_weight_rows"] += degree if not dense else 0
        stats["signed_sparse_weight_rows"] += (
            int(np.count_nonzero(high[row] < 0)) if not dense else 0
        )
        stats["sparse_integer_vector_adds"] += max(0, degree - 1) if not dense else 0
        stats["nonzero_integer_center_rows"] += int(
            anchor[row] != (128 if offset is not None else zero_point[row])
        )
        stats["floating_offset_rows"] += int(offset is not None)
    packet = assemble(
        records,
        codes.shape,
        b"B9F1" if offset is not None else b"B9I1",
        stats,
        row_alignment,
    )
    assert len(packet.payload) == sum(
        stats[key]
        for key in (
            "context_bytes",
            "row_header_bytes",
            "low_bytes",
            "index_bytes",
            "bitmap_bytes",
            "padding_bytes",
        )
    )
    return packet


def decode(payload, *, row_alignment=1):
    alignment_check(row_alignment)
    if len(payload) < CONTEXT.size:
        raise ValueError("truncated packet context")
    magic, m, k = CONTEXT.unpack_from(payload)
    if (
        magic not in (b"B9I1", b"B9F1", b"U9I1", b"U9F1")
        or not 1 <= m <= 128
        or not 1 <= k <= 256
    ):
        raise ValueError("known packet context and M/K bounds required")
    offset = np.empty(m, np.float32) if magic in (b"B9F1", b"U9F1") else None
    uniform = magic.startswith(b"U9")
    steps, z = np.empty(m, np.float32), np.empty(m, np.int32)
    codes = np.empty((m, k), np.int32)
    cursor = CONTEXT.size

    def take(count):
        nonlocal cursor
        if cursor + count > len(payload):
            raise ValueError("truncated row payload")
        data = payload[cursor : cursor + count]
        cursor += count
        return data

    def padding():
        if any(take(-cursor % row_alignment)):
            raise ValueError("external alignment padding must be zero")

    padding()
    for row in range(m):
        if uniform:
            step, zero = RAW_ROW.unpack(take(RAW_ROW.size))
            flags = count = 0
        else:
            step, zero, flags, count = ROW.unpack(take(ROW.size))
        mode = flags & 3
        if (
            flags & ~131
            or count > min(64, k)
            or zero > 511
            or not np.isfinite(step)
            or step <= 0
        ):
            raise ValueError("invalid row header")
        steps[row], z[row] = step, zero
        if offset is not None:
            offset[row] = OFFSET.unpack(take(OFFSET.size))[0]
            if not np.isfinite(offset[row]):
                raise ValueError("finite floating offset required")
        if uniform:
            codes[row] = unpack(take((9 * k + 7) // 8), k, 9)
            padding()
            continue
        low = np.frombuffer(take(k), dtype=np.int8).astype(np.int32)
        high = np.zeros(k, np.int32)
        if flags & BITMAP:
            width = 1 if mode < 2 else 2
            words = unpack(take((k * width + 7) // 8), k, width)
            if mode >= 2:
                if np.any(words == 3):
                    raise ValueError("invalid ternary bitmap digit")
                high = np.where(words == 2, -1, words.astype(np.int32))
            else:
                high = words.astype(np.int32) * (-1 if mode == 1 else 1)
            if (count and np.count_nonzero(high) != count) or (
                not count and (mode != 0 or not np.any(high))
            ):
                raise ValueError("bitmap count/route mismatch")
        elif count:
            width = 8 if mode < 2 else 9
            words = unpack(take((count * width + 7) // 8), count, width)
            indices = (words & 255).astype(np.int32)
            if np.any(indices >= k) or np.any(np.diff(indices) <= 0):
                raise ValueError("sorted distinct valid sparse indices required")
            signs = (
                np.where(words & 256, -1, 1) if mode >= 2 else (-1 if mode == 1 else 1)
            )
            high[indices] = signs
        anchor = (128, 384, 256, min(384, max(128, zero)))[mode]
        codes[row] = low + 256 * high + anchor
        if np.any((codes[row] < 0) | (codes[row] > 511)):
            raise ValueError("decoded unsigned9 code outside its domain")
        padding()
    if cursor != len(payload):
        raise ValueError("trailing packet payload")
    return Decoded(codes, z, steps, offset)
