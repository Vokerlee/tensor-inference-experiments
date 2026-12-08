"""Read leading C-order rows without materializing a complete NPZ member.

This does not validate the unread payload or whole-member CRC. A caller using
captured research data must separately verify its complete archive hash.
"""

from math import prod
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def read_prefix(path, key, rows):
    if (
        not isinstance(key, str)
        or not key
        or Path(key).name != key
        or type(rows) is not int
        or rows < 1
    ):
        raise ValueError("a direct member key and positive prefix row count required")
    with ZipFile(path) as archive:
        name = key + ".npy"
        if archive.namelist().count(name) != 1:
            raise ValueError("one unique named array member required")
        info = archive.getinfo(name)
        with archive.open(info) as stream:
            version = np.lib.format.read_magic(stream)
            reader = {
                (1, 0): np.lib.format.read_array_header_1_0,
                (2, 0): np.lib.format.read_array_header_2_0,
            }.get(version)
            if reader is None:
                raise ValueError("NPY version 1 or 2 required")
            shape, fortran, dtype = reader(stream)
            if (
                fortran
                or not shape
                or min(shape) < 1
                or rows > shape[0]
                or dtype.kind not in "biufc"
            ):
                raise ValueError("bounded C-order numeric rows required")
            if info.file_size != stream.tell() + prod(shape) * dtype.itemsize:
                raise ValueError("member size does not match its array header")
            size = rows * prod(shape[1:]) * dtype.itemsize
            data = stream.read(size)
            if len(data) != size:
                raise ValueError("incomplete prefix payload")
    values = np.frombuffer(data, dtype=dtype).reshape((rows, *shape[1:])).copy()
    return values, dict(
        full_shape=list(shape),
        prefix_shape=list(values.shape),
        prefix_payload_bytes=size,
        full_payload_bytes=prod(shape) * dtype.itemsize,
        whole_payload_validated=False,
    )
