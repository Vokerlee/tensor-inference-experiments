"""Bounded pinned SANA input/weight acquisition for one declared linear pilot.

Only a 1.18 MB tensor slice is requested. Ignored ranges are fatal. Temporary
weights never enter result capsules. This module does not load a model.
"""

from hashlib import sha256
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen

import numpy as np


REPOSITORY = "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
REVISION = "aa76e7f4f4928f378716b6716a2130fba3caf5b1"
FILENAME = "vae/diffusion_pytorch_model.safetensors"
TOTAL_BYTES = 1249044836
FULL_LFS_SHA = "dfd991d1b54ffabf22745c5885589d8f2a7bc59930d95d92bd741c4fc64454bb"
INPUT_SHA = "f6c6997829c3afb520c1ee9d7bd9e3e08039208bf5da16c24574e38364bf11a2"
INPUT_PATH = Path("reports/statistics/2026-12-01-shared-source-adaptive/decoder-inputs-holdout-20261123/inputs.npz")
TENSOR = "decoder.conv_in.weight"
DESCRIPTOR = dict(dtype="F32", shape=[1024, 32, 3, 3], data_offsets=[4096, 1183744])


def read_range(url, start, end, *, maximum, opener=urlopen, total_bytes=TOTAL_BYTES):
    length = end - start + 1
    if start < 0 or length < 1 or length > maximum or end >= total_bytes:
        raise ValueError("range exceeds its fixed acquisition budget")
    request = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with opener(request, timeout=20) as response:
        expected = f"bytes {start}-{end}/{total_bytes}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError("server did not honor the exact bounded range")
        if int(response.headers.get("Content-Length", -1)) != length:
            raise ValueError("unexpected bounded response length")
        data = response.read(length + 1)
        if len(data) != length:
            raise ValueError("truncated or oversized range response")
        return data


def fetch_weight_slice(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{FILENAME}"
    tree_url = f"https://huggingface.co/api/models/{REPOSITORY}/tree/{REVISION}/vae"
    with urlopen(tree_url, timeout=20) as response:
        data = response.read(65537)
    if len(data) > 65536:
        raise ValueError("weight metadata exceeds its fixed limit")
    record = next(item for item in json.loads(data) if item["path"] == FILENAME)
    if record["size"] != TOTAL_BYTES or record["lfs"]["oid"] != FULL_LFS_SHA:
        raise ValueError("pinned full-file metadata differs from the frozen source")
    first = read_range(url, 0, 7, maximum=8)
    header_bytes = struct.unpack("<Q", first)[0]
    if header_bytes != 43728 or header_bytes > 1024**2:
        raise ValueError("unexpected safetensors header size")
    header = read_range(url, 8, 7 + header_bytes, maximum=1024**2)
    if json.loads(header)[TENSOR] != DESCRIPTOR:
        raise ValueError("pinned selected tensor descriptor changed")
    start, stop = (8 + header_bytes + value for value in DESCRIPTOR["data_offsets"])
    selected = read_range(url, start, stop - 1, maximum=2 * 1024**2)
    path = directory / "decoder-conv-in.f32"
    path.write_bytes(selected)
    return dict(repository=REPOSITORY, revision=REVISION, filename=FILENAME,
                tensor=TENSOR, descriptor=DESCRIPTOR, full_file_bytes=TOTAL_BYTES,
                full_file_sha_from_lfs_metadata=FULL_LFS_SHA, full_file_bytes_verified=False,
                header_sha256=sha256(header).hexdigest(),
                selected_bytes=len(selected), selected_sha256=sha256(selected).hexdigest(),
                ranges=[[0, 7], [8, 7 + header_bytes], [start, stop - 1]])


def inputs(root):
    path = Path(root) / INPUT_PATH
    with path.open("rb") as stream:
        if sha256(stream.read()).hexdigest() != INPUT_SHA:
            raise ValueError("saved decoder input archive changed")
    with np.load(path, allow_pickle=False) as archive:
        values = archive["inputs"]  # Never read the old raw/images members.
    if values.shape != (4, 32, 32, 32) or values.dtype != np.dtype("<f4"):
        raise ValueError("unexpected saved decoder input layout")
    if not np.isfinite(values).all() or np.any(values.view(np.uint32) & 0xFFFF):
        raise ValueError("finite, already-BF16 decoder arguments required")
    return values


def quantize(values, bits):
    if bits not in (4, 8) or not np.isfinite(values).all():
        raise ValueError("finite values and a declared INT4/INT8 candidate required")
    maximum = np.max(np.abs(values), axis=1, keepdims=True)
    _, exponents = np.frexp(maximum)
    exponents -= bits - 1
    limit = (1 << (bits - 1)) - 1
    exponents += maximum > np.ldexp(np.float32(limit), exponents)
    exponents = np.where(maximum > 0, exponents, 0).astype(np.int32)
    codes = np.clip(np.rint(np.ldexp(values.astype(np.float64), -exponents)), -limit, limit)
    reconstructed = np.ldexp(codes, exponents).astype(np.float32)
    if not np.isfinite(reconstructed).all() or np.any(reconstructed.view(np.uint32) & 0xFFFF):
        raise ValueError("candidate reconstruction is not finite BF16")
    return reconstructed, exponents[:, 0]


def bf16_weights(directory):
    original = np.fromfile(Path(directory) / "decoder-conv-in.f32", dtype="<f4").reshape(1024, 32, 3, 3)
    if not np.isfinite(original).all():
        raise ValueError("nonfinite trained weights")
    words = original.view(np.uint32)
    rounded = (words + np.uint32(0x7FFF) + ((words >> 16) & 1)) & np.uint32(0xFFFF0000)
    if not np.isfinite(rounded.view(np.float32)).all():
        raise ValueError("weight BF16 conversion overflow")
    return rounded.reshape(1024, 288).T.copy()


def windows(values):
    if values.dtype == object:
        padded = np.empty((values.shape[0], values.shape[1], 34, 34), dtype=object)
        padded.fill(0)  # Keep Python integers, including every padding zero.
        padded[:, :, 1:-1, 1:-1] = values
    else:
        padded = np.pad(values, ((0, 0), (0, 0), (1, 1), (1, 1)))
    view = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3))
    return view.transpose(0, 2, 3, 1, 4, 5).reshape(4, 32, 32, 288)
