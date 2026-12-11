"""Package existing selected FP32 row bytes without importing array libraries.

The committed input manifest is the portable specification. Repacking requires
the recorded parent captures; numerical reproduction uses the small capsule
and does not require those original archives. No model parameters are copied.
"""

import argparse
import ast
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "reports/statistics/2026-12-11-full-output-inputs/manifest.json"


def selected_npy_rows(stream, indices):
    prefix = stream.read(8)
    if prefix != b"\x93NUMPY\x01\x00":
        raise ValueError("Recorded version-one NPY rows required")
    length = struct.unpack("<H", stream.read(2))[0]
    header = ast.literal_eval(stream.read(length).decode("latin1"))
    shape = header["shape"]
    if (header["descr"] != "<f4" or header["fortran_order"]
            or len(shape) != 2 or indices != sorted(set(indices))
            or not indices or indices[0] < 0 or indices[-1] >= shape[0]):
        raise ValueError("Unique ascending valid rows of a C-order FP32 matrix required")
    offset = 10 + length
    row_bytes = shape[1] * 4
    payload = bytearray()
    for index in indices:
        stream.seek(offset + index * row_bytes)
        row = stream.read(row_bytes)
        if len(row) != row_bytes:
            raise ValueError("Truncated source row")
        payload.extend(row)
    text = repr(dict(descr="<f4", fortran_order=False,
                     shape=(len(indices), shape[1]))).encode("latin1")
    padded = text + b" " * ((-10 - len(text) - 1) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(padded)) + padded + payload


def package(root, manifest, destination):
    output = io.BytesIO()
    members = {}
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as capsule:
        for case in manifest["cases"]:
            path = (root / case["parent_archive"]).resolve()
            path.relative_to(root.resolve())
            with path.open("rb") as source:
                if sha256(source.read()).hexdigest() != case["parent_archive_sha256"]:
                    raise ValueError("Recorded parent archive changed")
            with zipfile.ZipFile(path) as archive, archive.open(case["parent_member"]) as stream:
                data = selected_npy_rows(stream, case["selected_rows"])
            if len(data) > 1024**2:
                raise ValueError("A source slice exceeds the small-input bound")
            info = zipfile.ZipInfo(case["source"], date_time=(2026, 12, 11, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            capsule.writestr(info, data)
            members[case["source"]] = sha256(data).hexdigest()
    raw = output.getvalue()
    if len(raw) > 4 * 1024**2:
        raise ValueError("The complete source capsule exceeds its bound")
    with destination.open("xb") as stream:
        stream.write(raw)
    return dict(capsule_sha256=sha256(raw).hexdigest(), capsule_bytes=len(raw), members=members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(ROOT, json.loads(args.manifest.read_text()), args.output), indent=2))


if __name__ == "__main__":
    main()
