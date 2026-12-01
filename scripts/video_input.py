"""Read exact preprocessed RGB bytes and validate their original media provenance."""

import hashlib
import json
from pathlib import Path

import numpy as np


def load(directory: Path, *, frames: int, height: int, width: int):
    manifest = json.loads((directory / "source.json").read_text())
    media = Path(manifest.get("media_file", "bear.mp4"))
    if media.name != str(media) or media.suffix not in (".mp4", ".avi", ".webm"):
        raise ValueError("a local media basename with supported container suffix is required")
    with (directory / media).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"]:
            raise ValueError("original media differs from declared source hash")
    frame_path = directory / "frames.rgb"
    with frame_path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if "frames_sha256" in manifest and sha != manifest["frames_sha256"]:
        raise ValueError("preprocessed RGB bytes differ from declared hash")
    pixels = np.fromfile(frame_path, dtype=np.uint8)
    if min(frames, height, width) < 1 or pixels.size != frames * height * width * 3:
        raise ValueError("raw RGB size differs from declared frame geometry")
    return pixels.reshape(frames, height, width, 3), manifest, media.name
