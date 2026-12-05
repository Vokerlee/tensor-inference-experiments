"""Lossless live-shape INT8 bank packets with explicit full-bank expansion.

Dense, CSR, CSC and bitmap are established representations. These reference
packets compare actual bytes and decoding, not a new codec, compressed reader
throughput or target energy. Physical array banks remain 256x128 bytes.
"""

import struct

import numpy as np


HEADER = struct.Struct("<4sBHHI")
FORMATS = {"zero": 0, "dense": 1, "csr": 2, "csc": 3, "bitmap": 4}


def encode(values, format):
    if (
        values.dtype != np.int8
        or values.ndim != 2
        or not 1 <= values.shape[0] <= 256
        or not 1 <= values.shape[1] <= 128
        or format not in FORMATS
    ):
        raise ValueError("live INT8 K256/N128 matrix and known format required")
    rows, columns = values.shape
    count = int(np.count_nonzero(values))
    header = HEADER.pack(b"IBP1", FORMATS[format], rows, columns, count)
    if format == "zero":
        if count:
            raise ValueError("zero encoding requires zero matrix")
        return header
    if format == "dense":
        return header + values.tobytes()
    if format == "bitmap":
        mask = values.ravel() != 0
        return (
            header
            + np.packbits(mask, bitorder="little").tobytes()
            + values.ravel()[mask].tobytes()
        )
    ordered = values if format == "csr" else values.T
    pointers = [0]
    indices = []
    data = []
    for row in ordered:
        nonzero = np.flatnonzero(row)
        indices.extend(nonzero.tolist())
        data.extend(row[nonzero].tolist())
        pointers.append(len(indices))
    return (
        header
        + np.array(pointers, dtype="<u2").tobytes()
        + np.array(indices, np.uint8).tobytes()
        + np.array(data, np.int8).tobytes()
    )


def decode(payload):
    if len(payload) < HEADER.size:
        raise ValueError("truncated INT8 bank header")
    magic, tag, rows, columns, count = HEADER.unpack_from(payload)
    if (
        magic != b"IBP1"
        or tag not in FORMATS.values()
        or not 1 <= rows <= 256
        or not 1 <= columns <= 128
        or count > rows * columns
    ):
        raise ValueError("invalid INT8 bank header")
    data = memoryview(payload)[HEADER.size :]
    result = np.zeros((rows, columns), np.int8)
    if tag == 0:
        if count or len(data):
            raise ValueError("invalid zero bank")
    elif tag == 1:
        if len(data) != rows * columns:
            raise ValueError("invalid dense bank length")
        result[:] = np.frombuffer(data, np.int8).reshape(rows, columns)
    elif tag == 4:
        maskbytes = (rows * columns + 7) // 8
        if len(data) != maskbytes + count:
            raise ValueError("invalid bitmap bank length")
        bits = np.unpackbits(
            np.frombuffer(data[:maskbytes], np.uint8), bitorder="little"
        )
        if bits[rows * columns :].any() or int(bits.sum()) != count:
            raise ValueError("invalid bitmap population or padding")
        values = np.frombuffer(data[maskbytes:], np.int8)
        if np.any(values == 0):
            raise ValueError("zero bitmap payload entry")
        result.ravel()[bits[: rows * columns].astype(bool)] = values
    else:
        extent = rows if tag == 2 else columns
        width = columns if tag == 2 else rows
        offset = 2 * (extent + 1)
        if len(data) != offset + 2 * count:
            raise ValueError("invalid indexed bank length")
        pointers = np.frombuffer(data[:offset], "<u2").astype(np.int32)
        index = np.frombuffer(data[offset : offset + count], np.uint8)
        values = np.frombuffer(data[offset + count :], np.int8)
        if (
            pointers[0] != 0
            or pointers[-1] != count
            or np.any(np.diff(pointers) < 0)
            or np.any(index >= width)
            or np.any(values == 0)
        ):
            raise ValueError("invalid sparse pointers or values")
        matrix = result if tag == 2 else result.T
        for row in range(extent):
            first, last = pointers[row : row + 2]
            selected = index[first:last].astype(np.int32)
            if np.any(np.diff(selected) <= 0):
                raise ValueError("noncanonical sparse indices")
            matrix[row, selected] = values[first:last]
    if np.count_nonzero(result) != count:
        raise ValueError("bank population mismatch")
    return result


def variants(values):
    names = (
        ["dense", "csr", "csc", "bitmap"]
        if np.any(values)
        else ["zero", "dense", "csr", "csc", "bitmap"]
    )
    return {name: encode(values, name) for name in names}


def materialize(payload):
    """Reference allocation: decoded live matrix plus one full physical bank.

    A target single-write materializer must emit every one of256x128 cells;
    compressed backing bytes do not reduce these full-bank write obligations.
    This NumPy reference zeroes then copies and makes no single-write claim.
    """
    values = decode(payload)
    bank = np.zeros((256, 128), np.int8)
    bank[: values.shape[0], : values.shape[1]] = values
    return bank, dict(
        live_decode_bytes=values.nbytes,
        physical_bank_bytes=bank.nbytes,
        reference_zero_and_copy_write_bytes=bank.nbytes + values.nbytes,
        single_write_materialization_lower_bound_bytes=bank.nbytes,
    )
