"""Preserve a small owned result directory in a hosted job log, without artifacts."""

import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile


MAX_BYTES = 8 * 1024**2
ROOT = Path(__file__).resolve().parents[1]


def emit(directory: Path):
    directory = directory.resolve()
    directory.relative_to(ROOT / "results")
    paths = sorted(path for path in directory.rglob("*") if path.is_file())
    if not paths or any(path.is_symlink() for path in paths):
        raise ValueError("An owned nonempty result directory without symlinks is required")
    if sum(path.stat().st_size for path in paths) > MAX_BYTES:
        raise ValueError("The result exceeds the small-log capsule limit")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            name = path.relative_to(directory).as_posix()
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 11, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())
    data = output.getvalue()
    if len(data) > MAX_BYTES:
        raise ValueError("The encoded result exceeds the small-log capsule limit")
    print("BEGIN_RESEARCH_CAPSULE")
    print(json.dumps({"bytes": len(data), "sha256": sha256(data).hexdigest(),
                      "members": len(paths)}))
    text = base64.b64encode(data).decode("ascii")
    for first in range(0, len(text), 4096):
        print(text[first:first + 4096])
    print("END_RESEARCH_CAPSULE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    emit(parser.parse_args().directory)


if __name__ == "__main__":
    main()
