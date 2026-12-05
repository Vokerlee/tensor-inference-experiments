"""Independent exact packet replay and allocation/read inventories.

No producer packing, parsing or materialization helpers are imported. Inputs
are original expected integer matrices/vectors plus saved stream bytes.
"""

from collections import Counter
import hashlib
import struct

import numpy as np


FORMATS = {0: "zero", 1: "dense", 2: "csr", 3: "csc", 4: "bitmap"}


def make_stream(packets, alignment):
    position = 16 + 8 * len(packets)
    entries = []
    for data in packets:
        position = ((position + alignment - 1) // alignment) * alignment
        entries.append((position, len(data)))
        position += len(data)
    result = bytearray(((position + 63) // 64) * 64)
    struct.pack_into("<4sIII", result, 0, b"PST1", len(packets), alignment, 64)
    for i, ((start, size), data) in enumerate(zip(entries, packets)):
        struct.pack_into("<II", result, 16 + 8 * i, start, size)
        result[start : start + size] = data
    return bytes(result)


def parse_stream(raw):
    assert len(raw) >= 16
    magic, count, alignment, padding = struct.unpack_from("<4sIII", raw)
    assert (
        magic == b"PST1"
        and 0 < count <= 2**20
        and alignment in (1, 64)
        and padding == 64
    )
    end = 16 + 8 * count
    assert end <= len(raw)
    packets = []
    addresses = []
    for i in range(count):
        first, size = struct.unpack_from("<II", raw, 16 + 8 * i)
        assert (
            first == ((end + alignment - 1) // alignment) * alignment
            and size > 0
            and first + size <= len(raw)
        )
        assert not any(raw[end:first])
        packets.append(raw[first : first + size])
        addresses.append((first, size))
        end = first + size
    assert len(raw) == ((end + 63) // 64) * 64 and not any(raw[end:])
    lines = set()
    cold = 0
    for first, size in addresses:
        touched = set(range(first // 64, (first + size - 1) // 64 + 1))
        lines.update(touched)
        cold += 64 * len(touched)
    directory = 16 + count * 8
    directory_lines = set(range((directory + 63) // 64))
    result = dict(
        allocation_bytes=len(raw),
        packet_bytes=sum(map(len, packets)),
        directory_bytes=directory,
        padding_bytes=len(raw) - directory - sum(map(len, packets)),
        cold_independent_packet_read_bytes=cold,
        union_packet_read_bytes=64 * len(lines),
        directory_read_bytes=64 * len(directory_lines),
        union_packet_and_directory_read_bytes=64 * len(lines | directory_lines),
    )
    return packets, result


def check_stream(packets, record, witnesses):
    tight = make_stream(packets, 1)
    assert hashlib.sha256(tight).hexdigest() == record["tight_sha256"]
    assert parse_stream(tight)[1] == record["tight"]
    aligned = make_stream(packets, 64)
    assert parse_stream(aligned)[1] == record["aligned64"]
    assert hashlib.sha256(aligned).hexdigest() == record["aligned64_sha256"]
    expected = []
    seen = set()
    for index, payload in enumerate(packets):
        tag = FORMATS[payload[4]] if payload[:4] == b"IBP1" else str(payload[0])
        if tag in seen:
            continue
        seen.add(tag)
        array = f"witness-{record['stream_id']}-{tag}"
        expected.append(dict(packet_index=index, array=array))
        assert witnesses[array].dtype == np.uint8
        assert witnesses[array].tobytes() == payload
    assert record["witnesses"] == expected
    return packets


def expected_bank(matrix):
    rows, cols = matrix.shape
    count = int(np.count_nonzero(matrix))
    lengths = {}
    if not count:
        lengths["zero"] = 13
    lengths.update(
        dense=13 + rows * cols,
        csr=13 + 2 * (rows + 1) + 2 * count,
        csc=13 + 2 * (cols + 1) + 2 * count,
        bitmap=13 + (rows * cols + 7) // 8 + count,
    )
    selected = min(lengths, key=lengths.get)
    tag = next(k for k, v in FORMATS.items() if v == selected)
    header = struct.pack("<4sBHHI", b"IBP1", tag, rows, cols, count)
    if tag == 0:
        return header
    if tag == 1:
        return header + matrix.tobytes()
    if tag == 4:
        live = matrix.ravel() != 0
        return (
            header
            + np.packbits(live, bitorder="little").tobytes()
            + matrix.ravel()[live].tobytes()
        )
    values = matrix if tag == 2 else matrix.T
    major, index = np.nonzero(values)
    counts = np.bincount(major, minlength=values.shape[0])
    pointer = np.concatenate(([0], np.cumsum(counts))).astype("<u2")
    return (
        header
        + pointer.tobytes()
        + index.astype(np.uint8).tobytes()
        + values[major, index].tobytes()
    )


def bank_packet(expected, raw):
    magic, tag, rows, cols, count = struct.unpack_from("<4sBHHI", raw)
    assert magic == b"IBP1" and tag in FORMATS and expected.shape == (rows, cols)
    assert count == int(np.count_nonzero(expected))
    payload = memoryview(raw)[13:]
    actual = np.zeros((rows, cols), np.int8)
    if tag == 0:
        assert count == 0 and len(payload) == 0
    elif tag == 1:
        assert len(payload) == rows * cols
        actual[:] = np.frombuffer(payload, np.int8).reshape(rows, cols)
    elif tag == 4:
        size = (rows * cols + 7) // 8
        assert len(payload) == size + count
        mask = np.unpackbits(np.frombuffer(payload[:size], np.uint8), bitorder="little")
        assert not mask[rows * cols :].any() and int(mask.sum()) == count
        values = np.frombuffer(payload[size:], np.int8)
        assert np.all(values != 0)
        actual.reshape(-1)[np.flatnonzero(mask)] = values
    else:
        extent = rows if tag == 2 else cols
        size = 2 * (extent + 1)
        assert len(payload) == size + 2 * count
        pointers = np.frombuffer(payload[:size], "<u2").astype(np.int32)
        indices = np.frombuffer(payload[size : size + count], np.uint8).astype(np.int32)
        values = np.frombuffer(payload[size + count :], np.int8)
        target = actual if tag == 2 else actual.T
        assert (
            pointers[0] == 0
            and pointers[-1] == count
            and np.all(np.diff(pointers) >= 0)
        )
        assert np.all(indices < target.shape[1]) and np.all(values != 0)
        for i in range(extent):
            a, b = pointers[i : i + 2]
            assert np.all(np.diff(indices[a:b]) > 0)
            target[i, indices[a:b]] = values[a:b]
    np.testing.assert_array_equal(actual, expected)
    variants = {}
    if not count:
        variants["zero"] = 13
    variants.update(
        dense=13 + rows * cols,
        csr=13 + 2 * (rows + 1) + 2 * count,
        csc=13 + 2 * (cols + 1) + 2 * count,
        bitmap=13 + (rows * cols + 7) // 8 + count,
    )
    assert len(raw) == variants[FORMATS[tag]]
    assert FORMATS[tag] == min(variants, key=variants.get)
    return variants, FORMATS[tag]


def source_variants(vector):
    width = len(vector)
    high = np.where(np.abs(vector) > 127, (vector + 64) // 128, 0)
    low = (vector - 128 * high).astype(np.int8)
    active = high != 0
    count = int(active.sum())
    if not np.any(vector):
        payload = struct.pack("<BHH", 0, width, 0)
        return {"radix": payload, "fixed10": payload}
    radix = struct.pack("<BHH", 2 if count else 1, width, count) + low.tobytes()
    if count:
        radix += (
            np.packbits(active, bitorder="little").tobytes()
            + high[active].astype(np.int8).tobytes()
        )
    # Assemble the standard little-endian bit field using an independent
    # integer accumulator instead of the producer's matrix of individual bits.
    unsigned = 0
    for i, value in enumerate(vector):
        unsigned |= (int(value) & 1023) << (10 * i)
    fixed = struct.pack("<BHH", 3, width, 0) + unsigned.to_bytes(
        (width * 10 + 7) // 8, "little"
    )
    return dict(radix=radix, fixed10=fixed)


def source_packet(vector, raw):
    choices = source_variants(vector)
    selected = min(choices, key=lambda k: len(choices[k]))
    assert raw == choices[selected]
    return choices, selected


def check_banks(expected, record, witnesses, identity):
    packets = check_stream(
        [expected_bank(matrix) for _, matrix in expected], record, witnesses
    )
    assert len(expected) == len(record["banks"]) == len(packets)
    formats = Counter()
    checked = writes = peak = 0
    dense = []
    for (where, matrix), item, payload in zip(expected, record["banks"], packets):
        variants, format = bank_packet(matrix, payload)
        expanded = np.zeros((256, 128), np.int8)
        expanded[: matrix.shape[0], : matrix.shape[1]] = matrix
        assert item == dict(
            **where,
            shape=list(matrix.shape),
            identity=identity(matrix),
            expanded_identity=identity(expanded),
            nonzeros=int(np.count_nonzero(matrix)),
            variant_bytes=variants,
            selected=format,
        )
        checked += matrix.size * len(variants)
        formats[format] += 1
        if np.any(matrix):
            writes += 32768
            peak = max(peak, len(payload) + matrix.size + 32768)
        dense.append(
            struct.pack(
                "<4sBHHI", b"IBP1", 1, *matrix.shape, int(np.count_nonzero(matrix))
            )
            + matrix.tobytes()
        )
    assert (
        record["formats"] == dict(formats)
        and record["variant_values_checked"] == checked
    )
    assert record["expand_into_dense_bank_write_lower_bound_bytes"] == writes
    assert record["one_bank_decode_packet_and_live_scratch_bytes"] == peak
    assert record["dense_live_control"] == {
        name: parse_stream(make_stream(dense, a))[1]
        for name, a in [("tight", 1), ("aligned64", 64)]
    }
    return sum(matrix.size for _, matrix in expected)


def check_sources(expected, record, witnesses, identity):
    packets = []
    for _, wide in expected:
        for vector in wide.reshape(-1, wide.shape[-1]):
            choices = source_variants(vector)
            packets.append(choices[min(choices, key=lambda k: len(choices[k]))])
    check_stream(packets, record, witnesses)
    position = values = high_values = low_rows = high_rows = zeros = 0
    formats = Counter()
    fixed = []
    assert len(expected) == len(record["groups"])
    for (group, wide), item in zip(expected, record["groups"]):
        count = wide.shape[0] * wide.shape[1]
        assert item == dict(
            group=group,
            shape=list(wide.shape),
            identity=identity(wide),
            first_packet=position,
            packets=count,
        )
        high = np.where(np.abs(wide) > 127, (wide + 64) // 128, 0)
        low = wide - 128 * high
        values += wide.size
        high_values += int(np.count_nonzero(high))
        low_rows += int(np.any(low != 0, -1).sum())
        high_rows += int(np.any(high != 0, -1).sum())
        zeros += int(np.all(wide == 0, -1).sum())
        for vector in wide.reshape(-1, wide.shape[-1]):
            choices, format = source_packet(vector, packets[position])
            position += 1
            formats[format] += 1
            fixed.append(choices["fixed10"])
    assert position == len(packets)
    for name, value in dict(
        values=values,
        high_nonzero_values=high_values,
        low_nonzero_vectors=low_rows,
        high_nonzero_vectors=high_rows,
        zero_vectors=zeros,
        one_traversal_digit_carrier_bytes=256 * (low_rows + high_rows),
        variant_values_checked=2 * values,
        formats=dict(formats),
    ).items():
        assert record[name] == value, name
    assert record["fixed10_control"] == {
        name: parse_stream(make_stream(fixed, a))[1]
        for name, a in [("tight", 1), ("aligned64", 64)]
    }
    return values
