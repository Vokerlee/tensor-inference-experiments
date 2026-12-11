"""Read only pinned, bounded safetensors intervals; never download a whole model."""

from hashlib import sha256
import json
from pathlib import Path
import struct
import urllib.request

import numpy as np


MAX_RANGE = 16 * 1024**2


def fetch_range(url, start, size):
    if start < 0 or not 1 <= size <= MAX_RANGE:
        raise ValueError("A bounded positive byte range is required")
    end = start + size - 1
    request = urllib.request.Request(
        url + f"?operator_range={start}-{end}",
        headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206 or not response.headers.get(
            "Content-Range", ""
        ).startswith(f"bytes {start}-{end}/"):
            raise ValueError("Server must honor exactly the requested byte interval")
        raw = response.read(size + 1)
    if len(raw) != size:
        raise ValueError("Truncated or oversized range response")
    return raw


def decode(raw, entry):
    shape = entry["shape"]
    if entry["dtype"] == "BF16":
        words = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        values = np.left_shift(words, 16).view(np.float32)
    elif entry["dtype"] == "F32":
        values = np.frombuffer(raw, dtype="<f4")
    else:
        raise ValueError("Only the recorded BF16 and FP32 inputs are supported")
    if values.size != int(np.prod(shape)) or not np.isfinite(values).all():
        raise ValueError("The complete declared finite tensor is required")
    return values.astype(np.float64).reshape(shape)


def download_cases(selection, cache):
    """Store selected raw intervals only in an explicitly owned transient cache."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=False)
    headers, receipts, total = {}, [], 0
    for case in selection["cases"]:
        source = case["source"]
        url = (f"https://huggingface.co/{source['repository']}/resolve/"
               f"{source['revision']}/{source['path']}")
        if url not in headers:
            prefix = fetch_range(url, 0, 8)
            if prefix.hex() != source["prefix_hex"]:
                raise ValueError("Pinned safetensors header length changed")
            size = struct.unpack("<Q", prefix)[0]
            if not 1 <= size < 1024**2:
                raise ValueError("A bounded metadata header is required")
            raw = fetch_range(url, 8, size)
            if sha256(raw).hexdigest() != source["header_sha256"]:
                raise ValueError("Pinned complete safetensors header changed")
            headers[url] = json.loads(raw), 8 + size
        header, first = headers[url]
        receipt = {"index": case["index"], "tensors": {}}
        for kind in ("weight", "bias"):
            if case[kind] is None:
                continue
            entry, key = case[kind], case[kind + "_key"]
            if header[key] != entry:
                raise ValueError("Selected tensor differs from the pinned header")
            start, end = entry["data_offsets"]
            size = end - start
            total += size
            if total > selection["maximum_payload_bytes"]:
                raise ValueError("Selected payload exceeds the total download budget")
            raw = fetch_range(url, first + start, size)
            filename = f"case{case['index']:02d}-{kind}.bin"
            (cache / filename).write_bytes(raw)
            receipt["tensors"][kind] = dict(
                filename=filename, bytes=size, sha256=sha256(raw).hexdigest()
            )
        receipts.append(receipt)
    return dict(payload_bytes=total, cases=receipts)


def cached_tensor(cache, case, receipt, kind):
    record = receipt["tensors"][kind]
    path = Path(cache) / record["filename"]
    raw = path.read_bytes()
    if len(raw) != record["bytes"] or sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Transient selected payload changed")
    return decode(raw, case[kind])
