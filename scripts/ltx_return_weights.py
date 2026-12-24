"""Read the one pinned public VAE tensor required by the return audit."""

import hashlib
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen


ARCHIVE = Path("reports/statistics/2026-12-02-ltx-native-convolution-captures")
REVISION = "2101082f5eb5540770a2df43747feadb6f69b889"
URL = f"https://huggingface.co/Lightricks/LTX-Video-0.9.7-dev/resolve/{REVISION}/vae/diffusion_pytorch_model.safetensors"
LAYER = "up_blocks.2.upsamplers.0.conv.conv"
SHAPE = [1024, 256, 3, 3, 3]
EXPECTED = "826c322006d4c9037c69539b566ac29a1234d3a7c3694079b1ecca3d59076d83"


def read_range(offset, size, local_file=None):
    if offset < 0 or not 1 <= size <= 28311552:
        raise ValueError("outside the one-layer read limit")
    if local_file is not None:
        with local_file.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(size)
    else:
        span = f"{offset}-{offset + size - 1}"
        request = Request(URL, headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"})
        with urlopen(request, timeout=60) as response:
            if response.status != 206 or not response.headers.get(
                "Content-Range", ""
            ).startswith(f"bytes {span}/"):
                raise ValueError("range required, refusing full file")
            data = response.read(size + 1)
    if len(data) != size:
        raise ValueError("wrong byte count")
    return data


def bf16_words(data, dtype):
    if dtype == "BF16":
        return data
    # Match the archived conversion to nearest even before hashing.
    out = bytearray()
    for (x,) in struct.iter_unpack("<I", data):
        out.extend(((x + 32767 + ((x >> 16) & 1)) >> 16).to_bytes(2, "little"))
    return out


def load_layer(local_file=None):
    doc = json.loads((ARCHIVE / "owned-parent/report.json").read_text())
    record = doc["calls"][33]
    if (doc["checkpoint"]["revision"], record["layer"], record["weight_sha256"]) != (
        REVISION, LAYER, EXPECTED
    ):
        raise ValueError("archive identity changed")
    size, = struct.unpack("<Q", read_range(0, 8, local_file))
    if size > 1 << 20:
        raise ValueError("oversized header")
    header = json.loads(read_range(8, size, local_file))
    meta = header[f"decoder.{LAYER}.weight"]
    width = {"BF16": 2, "F32": 4}[meta["dtype"]]
    start, stop = meta["data_offsets"]
    if meta["shape"] != SHAPE or stop - start != width * 7077888:
        raise ValueError("unexpected layer shape")
    offset = 8 + size + start
    data = read_range(offset, stop - start, local_file)
    words = bf16_words(data, meta["dtype"])
    fp32 = bytearray(2 * len(words))
    fp32[2::4] = words[0::2]
    fp32[3::4] = words[1::2]
    if hashlib.sha256(fp32).hexdigest() != EXPECTED:
        raise ValueError("does not reproduce the archived layer")
    identity = dict(layer=LAYER, revision=REVISION, bf16_as_fp32_sha256=EXPECTED,
                    tensor_bytes=len(data), tensor_start=offset, dtype=meta["dtype"])
    return identity, words
