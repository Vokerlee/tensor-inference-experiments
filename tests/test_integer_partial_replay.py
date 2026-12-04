"""Known rescale/ascending-K outputs and poisoned-reference rejection."""

from pathlib import Path
import gzip
import hashlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_integer_partial_codec import check_case, read_parent


def test_lossless_storage_preserves_explicit_rescale_then_sum():
    q = np.tile(np.array([32768, -32769], dtype=np.int32)[None, :, None], (1, 1, 128))
    exponent = np.array([[[-8], [-7]]], dtype=np.int16)
    scaled = np.tile(
        np.array([128.0, -256.0078125], dtype=np.float32)[None, :, None], (1, 1, 128)
    )
    reference = np.full((1, 128), -128.0078125, dtype=np.float32)
    actual, classes, result = check_case(q, exponent, scaled, reference)
    np.testing.assert_array_equal(actual, reference)
    assert classes.tolist() == [24, 24]
    assert result["vectors"] == 2
    poisoned = scaled.copy()
    poisoned[0, 0, 0] += 1
    with pytest.raises(ValueError, match="identity"):
        check_case(q, exponent, poisoned, reference)


def test_parent_capsule_can_be_used_without_copying_its_arrays(tmp_path):
    raw = b'{"status": "complete"}\n'
    (tmp_path / "report.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    assert read_parent(tmp_path) == (
        {"status": "complete"},
        hashlib.sha256(raw).hexdigest(),
    )
