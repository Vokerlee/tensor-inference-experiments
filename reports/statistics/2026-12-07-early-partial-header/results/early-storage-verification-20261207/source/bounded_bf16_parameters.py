"""Read bounded output-row blocks from existing sharded BF16 safetensors.

Only index/header bytes and requested tensor intervals are read. The caller
can stream a complete tensor hash without mapping/loading a complete shard.
This host-side research reader is not an accelerator memory allocator.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from array_evidence_audit import digest

MAX_BLOCK_BYTES = 4 * 1024**2


@dataclass(frozen=True)
class Tensor:
    path: Path
    shape: tuple[int, ...]
    offset: int
    size: int
    signature: tuple[int, ...]
    header_sha256: str


def signature(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


class Parameters:
    def __init__(self, directory, *, index_sha256):
        self.directory = Path(directory)
        index = self.directory / "diffusion_pytorch_model.safetensors.index.json"
        if digest(index) != index_sha256:
            raise ValueError("checkpoint index differs from the recorded capture")
        data = json.loads(index.read_text(), object_pairs_hook=unique_object)
        self.mapping = data["weight_map"]
        if not isinstance(self.mapping, dict):
            raise ValueError("safetensors weight map required")
        self.headers = {}
        self.payload_bytes_read = 0
        self.peak_payload_block_bytes = 0

    def tensor(self, key, *, shape):
        expected = tuple(shape)
        if not expected or any(type(x) is not int or x < 1 for x in expected):
            raise ValueError("positive expected tensor dimensions required")
        filename = self.mapping[key]
        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or not filename.endswith(".safetensors")
        ):
            raise ValueError("a direct safetensors shard filename required")
        path = self.directory / filename
        current = signature(path)
        if filename not in self.headers:
            with path.open("rb") as stream:
                prefix = stream.read(8)
                if len(prefix) != 8:
                    raise ValueError("truncated safetensors prefix")
                size = struct.unpack("<Q", prefix)[0]
                if not 2 <= size < 1024**2 or size + 8 > current[2]:
                    raise ValueError("bounded complete safetensors header required")
                raw = stream.read(size)
            if len(raw) != size:
                raise ValueError("truncated safetensors header")
            self.headers[filename] = (
                json.loads(raw, object_pairs_hook=unique_object),
                size + 8,
                current,
                hashlib.sha256(raw).hexdigest(),
            )
        header, first, original, header_hash = self.headers[filename]
        if current != original:
            raise ValueError("checkpoint shard changed during observation")
        entry = header[key]
        offsets = entry["data_offsets"]
        if (
            entry["dtype"] != "BF16"
            or entry["shape"] != list(expected)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(x) is not int for x in offsets)
            or not 0 <= offsets[0] <= offsets[1]
            or offsets[1] - offsets[0] != 2 * int(np.prod(expected))
            or first + offsets[1] > current[2]
        ):
            raise ValueError("complete BF16 tensor with the declared shape required")
        return Tensor(
            path,
            expected,
            first + offsets[0],
            offsets[1] - offsets[0],
            original,
            header_hash,
        )

    def rows(self, tensor, start, count):
        if (
            type(start) is not int
            or type(count) is not int
            or not 0 <= start < tensor.shape[0]
            or not 1 <= count <= 128
            or start + count > tensor.shape[0]
        ):
            raise ValueError("one through128 valid consecutive output rows required")
        row_elements = int(np.prod(tensor.shape[1:]))
        size = count * row_elements * 2
        if size > MAX_BLOCK_BYTES:
            raise ValueError("requested payload exceeds the4MiB block bound")
        if signature(tensor.path) != tensor.signature:
            raise ValueError("checkpoint shard changed before payload read")
        with tensor.path.open("rb") as stream:
            stream.seek(tensor.offset + start * row_elements * 2)
            raw = stream.read(size)
        if len(raw) != size or signature(tensor.path) != tensor.signature:
            raise ValueError("truncated or changed checkpoint payload")
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        np.left_shift(bits, np.uint32(16), out=bits)
        values = bits.view(np.float32).reshape(count, *tensor.shape[1:])
        if not np.isfinite(values).all():
            raise ValueError("finite BF16 payload required for numerical experiments")
        values.flags.writeable = False
        self.payload_bytes_read += size
        self.peak_payload_block_bytes = max(self.peak_payload_block_bytes, size)
        return values, hashlib.sha256(raw).hexdigest()
