from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_source_extension_statistics import headers


def test_independent_full9_parser_checks_bitmap_and_padding():
    q = np.array([[[-255, 255, 255, 255, 255, 255, 255, 255, 255]]], np.int32)
    steps = np.ones((1, 1), np.float32)
    raw = struct.pack("<fB", 1, 32) + b"\xff\x01"
    sha, bitmaps = headers(q, steps, np.frombuffer(raw, np.uint8), sparse=False)
    assert len(sha) == 64 and bitmaps == 1
    for broken in [raw[:-1], raw + b"\x00", raw[:-1] + b"\xff"]:
        with pytest.raises(ValueError):
            headers(q, steps, np.frombuffer(broken, np.uint8), sparse=False)
