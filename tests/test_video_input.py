"""Exact input provenance is independent of model-specific decoder adapters."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from video_input import load


def test_rgb_and_original_media_hashes_are_enforced_for_generic_input(tmp_path):
    media, pixels = b"opaque-original-container", bytes(range(24))
    (tmp_path / "example.avi").write_bytes(media)
    (tmp_path / "frames.rgb").write_bytes(pixels)
    manifest = {"media_file": "example.avi", "sha256": hashlib.sha256(media).hexdigest(),
                "frames_sha256": hashlib.sha256(pixels).hexdigest()}
    (tmp_path / "source.json").write_text(json.dumps(manifest))
    values, _, name = load(tmp_path, frames=2, height=2, width=2)
    assert name == "example.avi"
    np.testing.assert_array_equal(values.flatten(), np.arange(24, dtype=np.uint8))
    (tmp_path / "frames.rgb").write_bytes(bytes(reversed(pixels)))
    with pytest.raises(ValueError, match="RGB bytes"):
        load(tmp_path, frames=2, height=2, width=2)


def test_media_paths_cannot_escape_input_directory(tmp_path):
    (tmp_path / "source.json").write_text('{"media_file":"../example.avi"}')
    with pytest.raises(ValueError, match="basename"):
        load(tmp_path, frames=1, height=1, width=1)
