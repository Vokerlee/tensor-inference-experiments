"""Lossless lane-synchronous 32-bit bank packing, a conditional layout oracle.

Each vector has a common 0/16/24-bit class and one POT exponent. Banks share
the bit offset. Metadata uses a separate sequential stream. This does not
implement an SRAM, a hardware codec, random indexing or a timing model.
"""

from dataclasses import dataclass
import struct

import numpy as np

from integer_partial_codec import widths


HEADER = struct.Struct("<4sIH")
EXPONENT = struct.Struct("<h")
MAGIC = {"adaptive": b"LBA1", "fixed24": b"LBF1"}


@dataclass(frozen=True)
class BankStream:
    words: np.ndarray
    metadata: bytes


@dataclass(frozen=True)
class SegmentedBanks:
    words: np.ndarray
    metadata: bytes
    offsets: np.ndarray
    lengths: tuple


def pack(partials, exponents, *, mode="adaptive"):
    classes = widths(partials)
    vectors, lanes = partials.shape
    if (
        mode not in MAGIC
        or vectors >= 1 << 32
        or lanes >= 1 << 16
        or not isinstance(exponents, np.ndarray)
        or exponents.dtype != np.int16
        or exponents.shape != (vectors,)
    ):
        raise ValueError(
            "supported mode/geometry and one INT16 exponent per vector required"
        )
    if mode == "fixed24":
        classes = np.full(vectors, 24, dtype=np.uint8)
    total_bits = int(classes.sum(dtype=np.uint64))
    words = np.empty(((total_bits + 31) // 32, lanes), dtype=np.uint32)
    metadata = bytearray(HEADER.pack(MAGIC[mode], vectors, lanes))
    reservoir = np.zeros(lanes, dtype=np.uint64)
    phase = index = 0
    for row, exponent, width in zip(partials, exponents, classes, strict=True):
        width = int(width)
        if mode == "adaptive":
            metadata.append(width)
        metadata.extend(EXPONENT.pack(int(exponent)))
        mask = (1 << width) - 1
        codes = row.astype(np.uint32).astype(np.uint64) & np.uint64(mask)
        reservoir |= codes << np.uint64(phase)
        phase += width
        # phase was less than32; adding at most24 needs at most one write.
        if phase >= 32:
            words[index] = (reservoir & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            index += 1
            reservoir >>= np.uint64(32)
            phase -= 32
    if phase:
        words[index] = reservoir.astype(np.uint32)
        index += 1
    if index != len(words):
        raise ValueError("internal bank-word count mismatch")
    return BankStream(words, bytes(metadata))


def unpack(stream, *, max_elements=1 << 24):
    data = memoryview(stream.metadata)
    if len(data) < HEADER.size:
        raise ValueError("truncated bank metadata")
    magic, vectors, lanes = HEADER.unpack_from(data)
    if magic not in MAGIC.values() or not vectors or not lanes:
        raise ValueError("invalid bank metadata header")
    if (
        type(max_elements) is not int
        or max_elements < 1
        or vectors * lanes > max_elements
    ):
        raise ValueError("decoded bank array exceeds the declared element limit")
    adaptive = magic == MAGIC["adaptive"]
    stride = 3 if adaptive else 2
    if len(data) != HEADER.size + vectors * stride:
        raise ValueError("bank metadata length differs from its declared framing")
    classes = np.empty(vectors, dtype=np.uint8)
    exponents = np.empty(vectors, dtype=np.int16)
    for index in range(vectors):
        offset = HEADER.size + stride * index
        width = data[offset] if adaptive else 24
        if width not in (0, 16, 24):
            raise ValueError("unsupported bank-vector width")
        classes[index] = width
        exponents[index] = EXPONENT.unpack_from(data, offset + int(adaptive))[0]
    bits = int(classes.sum(dtype=np.uint64))
    words = stream.words
    if (
        not isinstance(words, np.ndarray)
        or words.dtype != np.uint32
        or words.shape != ((bits + 31) // 32, lanes)
    ):
        raise ValueError("bank data shape or type differs from the declared widths")
    if bits % 32 and (words[-1] >> np.uint32(bits % 32)).any():
        raise ValueError("nonzero padding beyond the final bank payload")
    values = np.zeros((vectors, lanes), dtype=np.int32)
    position = 0
    for index, width in enumerate(classes):
        width = int(width)
        if not width:
            continue
        word, shift = divmod(position, 32)
        low = words[word].astype(np.uint64) >> np.uint64(shift)
        if shift + width > 32:
            low |= words[word + 1].astype(np.uint64) << np.uint64(32 - shift)
        unsigned = (low & np.uint64((1 << width) - 1)).astype(np.int32)
        sign = 1 << (width - 1)
        values[index] = (unsigned ^ sign) - sign
        position += width
    return values, exponents


def pack_segments(partials, exponents, lengths, *, mode="adaptive"):
    """Reset bank alignment per segment, retaining a shared metadata stream.

    Lengths are supplied by the known execution geometry. Offset-directory
    storage is separate; constant-width offsets can instead be derived.
    """
    lengths = tuple(lengths)
    if (
        not lengths
        or any(type(n) is not int or n < 1 for n in lengths)
        or sum(lengths) != len(partials)
    ):
        raise ValueError("positive segment lengths must cover every vector")
    words, records, offsets = [], [], [0]
    first = 0
    for count in lengths:
        stream = pack(
            partials[first : first + count], exponents[first : first + count], mode=mode
        )
        words.append(stream.words)
        records.append(stream.metadata[HEADER.size :])
        offsets.append(offsets[-1] + len(stream.words))
        first += count
    if offsets[-1] >= 1 << 32:
        raise ValueError("bank stream exceeds its UINT32 word directory")
    metadata = HEADER.pack(MAGIC[mode], len(partials), partials.shape[1]) + b"".join(
        records
    )
    return SegmentedBanks(
        np.concatenate(words), metadata, np.array(offsets, dtype=np.uint32), lengths
    )


def unpack_segments(stream, *, max_elements=1 << 24):
    if len(stream.metadata) < HEADER.size:
        raise ValueError("truncated segmented metadata")
    magic, vectors, lanes = HEADER.unpack_from(stream.metadata)
    lengths = stream.lengths
    if (
        magic not in MAGIC.values()
        or not lengths
        or any(type(n) is not int or n < 1 for n in lengths)
        or sum(lengths) != vectors
        or not lanes
        or type(max_elements) is not int
        or max_elements < 1
        or vectors * lanes > max_elements
    ):
        raise ValueError("invalid or oversized segmented geometry")
    stride = 3 if magic == MAGIC["adaptive"] else 2
    if len(stream.metadata) != HEADER.size + vectors * stride:
        raise ValueError("segmented metadata size differs from geometry")
    offsets = stream.offsets
    if (
        not isinstance(offsets, np.ndarray)
        or offsets.dtype != np.uint32
        or offsets.shape != (len(lengths) + 1,)
        or offsets[0] != 0
        or offsets[-1] != len(stream.words)
        or (offsets[1:] < offsets[:-1]).any()
    ):
        raise ValueError("invalid segment word directory")
    values = np.empty((vectors, lanes), dtype=np.int32)
    exponents = np.empty(vectors, dtype=np.int16)
    first = 0
    for index, count in enumerate(lengths):
        header = HEADER.pack(magic, count, lanes)
        records = stream.metadata[
            HEADER.size + first * stride : HEADER.size + (first + count) * stride
        ]
        segment = BankStream(
            stream.words[int(offsets[index]) : int(offsets[index + 1])],
            header + records,
        )
        values[first : first + count], exponents[first : first + count] = unpack(
            segment, max_elements=max_elements
        )
        first += count
    return values, exponents
