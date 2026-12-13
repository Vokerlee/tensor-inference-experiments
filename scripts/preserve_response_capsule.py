"""Preserve complete failed storage evidence without treating it as a pass.

Successful evidence still has the unchanged 8 MiB raw-member limit. A failed
oversized result is separately labelled and split into bounded log capsules so
the failure itself remains recoverable. This does not relax admission or retry
the numerical experiment. No artifacts, cache or external upload is used.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from research_log_capsule import MAX_BYTES, ROOT, emit


MAX_FAILED_BYTES = 16 * 1024**2
PART_BYTES = 3 * 1024**2


def preserve(directory: Path) -> None:
    directory = directory.resolve()
    directory.relative_to(ROOT / "results")
    paths = sorted(path for path in directory.rglob("*") if path.is_file())
    if not paths or any(path.is_symlink() for path in paths):
        raise ValueError("An owned, nonempty result without symlinks is required")
    sizes = {path.relative_to(directory).as_posix(): path.stat().st_size for path in paths}
    total = sum(sizes.values())
    print(json.dumps(dict(raw_bytes=total, member_bytes=sizes)), flush=True)
    if total <= MAX_BYTES:
        emit(directory)
        return
    if total > MAX_FAILED_BYTES:
        raise ValueError("Failed-storage recovery also has a fixed upper bound")
    print("BEGIN_RESPONSE_FAILURE_INDEX", flush=True)
    print(json.dumps(dict(status="FAILED; raw success budget exceeded", raw_bytes=total,
                          success_limit=MAX_BYTES, recovery_limit=MAX_FAILED_BYTES,
                          files={path.relative_to(directory).as_posix():
                                 dict(bytes=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest())
                                 for path in paths})), flush=True)
    print("END_RESPONSE_FAILURE_INDEX", flush=True)
    parts = directory.with_name(directory.name + "-failed-parts")
    parts.mkdir(exist_ok=False)
    number = 0
    for path in paths:
        with path.open("rb") as stream:
            offset = 0
            while data := stream.read(PART_BYTES):
                part = parts / f"part-{number:04d}"
                part.mkdir()
                (part / "data.bin").write_bytes(data)
                (part / "index.json").write_text(json.dumps(dict(file=path.relative_to(directory).as_posix(),
                     offset=offset, bytes=len(data), sha256=sha256(data).hexdigest())) + "\n")
                emit(part)
                offset += len(data)
                number += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    preserve(parser.parse_args().directory)
