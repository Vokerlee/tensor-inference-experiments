"""Read the frozen small W8 input with standard-library FP32 reconstruction."""

import ast
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import zipfile


INPUT = Path("data/whole-receiver-scope-20261215")
FORMAT = "whole-receiver-scope-v1"


def npy(raw: bytes) -> tuple[dict, bytes]:
    if raw[:6] != b"\x93NUMPY" or raw[6:8] not in (b"\x01\x00", b"\x02\x00"):
        raise ValueError("unsupported NPY header")
    width = 2 if raw[6] == 1 else 4
    size = int.from_bytes(raw[8:8 + width], "little")
    if not 0 < size < 4096:
        raise ValueError("unbounded NPY header")
    offset = 8 + width + size
    header = ast.literal_eval(raw[8 + width:offset].decode("latin1").strip())
    if header["fortran_order"]:
        raise ValueError("row-major input required")
    return header, raw[offset:]


def load(root: Path) -> tuple[list[list[float]], dict]:
    directory = root / INPUT
    manifest = json.loads((directory / "manifest.json").read_text())
    blob = (directory / "weights.zip").read_bytes()
    if sha256(blob).hexdigest() != manifest["archive_sha256"]:
        raise ValueError("input archive identity")
    arrays = {}
    with zipfile.ZipFile(directory / "weights.zip") as archive:
        if sorted(archive.namelist()) != sorted(m["name"] for m in manifest["members"]):
            raise ValueError("input member set")
        for member in manifest["members"]:
            raw = archive.read(member["name"])
            if len(raw) != member["bytes"] or sha256(raw).hexdigest() != member["npy_sha256"]:
                raise ValueError("input member identity")
            arrays[member["name"].rsplit(".", 2)[-2]] = npy(raw)
    codes_header, codes_raw = arrays["codes"]
    steps_header, steps_raw = arrays["steps"]
    meta = manifest["metadata"]
    if manifest["shape"] != [768, 192] or codes_header != {
        "descr": "|i1", "fortran_order": False, "shape": (768, 1, 256)
    } or steps_header != {
        "descr": "<f4", "fortran_order": False, "shape": (768, 1)
    }:
        raise ValueError("frozen input shapes/dtypes")
    if len(codes_raw) != 768 * 256 or len(steps_raw) != 768 * 4:
        raise ValueError("input payload length")
    for kind, raw in (("codes", codes_raw), ("steps", steps_raw)):
        if sha256(raw).hexdigest() != meta[kind + "_identity"]["sha256"]:
            raise ValueError("raw array identity")
    codes = struct.unpack(f"<{len(codes_raw)}b", codes_raw)
    steps = struct.unpack("<768f", steps_raw)
    result, restored = [], bytearray()
    for row, step in enumerate(steps):
        if not math.isfinite(step) or step <= 0:
            raise ValueError("finite positive FP32 step required")
        block = codes[256 * row:256 * (row + 1)]
        if any(block[192:]) or any(abs(code) > 127 for code in block):
            raise ValueError("padding or code range")
        # A binary32 significand times a seven-bit integer is exact in binary64.
        packed = struct.pack("<192f", *(code * step for code in block[:192]))
        values = list(struct.unpack("<192f", packed))
        if not all(map(math.isfinite, values)):
            raise ValueError("nonfinite reconstruction")
        restored.extend(packed)
        result.append(values)
    if sha256(restored).hexdigest() != meta["reconstructed_identity"]["sha256"]:
        raise ValueError("reconstructed FP32 identity")
    return result, manifest


def synthetic() -> list[tuple[str, list[list[float]], int]]:
    h = [[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0],
         [1.0, 1.0, -1.0, -1.0], [1.0, -1.0, -1.0, 1.0]]
    diagonal = [[float(1 << i) if i == j else 0.0 for j in range(4)]
                for i in range(4)]
    return [("repeated-h4", h + h, 2),
            ("repeated-diagonal", diagonal + diagonal, 2)]
