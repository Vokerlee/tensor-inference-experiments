"""Independent format evidence checks reject changed bytes and references."""

import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ltx_projection_formats import arrays, close, exact


def test_source_replay_distinguishes_signed_zero_and_storage_type():
    exact(np.array([1.0], np.float32), np.array([1.0], np.float32), "changed")
    for changed in [np.array([-0.0], np.float32), np.array([0.0], np.float64)]:
        with pytest.raises(ValueError):
            exact(np.array([0.0], np.float32), changed, "changed")


def test_numeric_receiving_checks_require_shape_finiteness_and_tight_agreement():
    value = np.array([1.0, 2.0])
    close(value, value.copy(), "changed")
    for changed in [value[:, None], np.array([1.0, 2.01]), np.array([1.0, np.nan])]:
        with pytest.raises(ValueError):
            close(value, changed, "changed")


def test_evidence_loader_checks_hash_and_containment_before_reading(tmp_path):
    path = tmp_path / "arrays.npz"
    np.savez_compressed(path, source=np.array([[1.0]], dtype=np.float32))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    entry = {"arrays": path.name, "arrays_sha256": sha}
    assert arrays(tmp_path, entry)["source"].item() == 1
    entry["arrays"] = "../arrays.npz"
    with pytest.raises(ValueError):
        arrays(tmp_path, entry)
    entry.update(arrays=path.name, arrays_sha256="0" * 64)
    with pytest.raises(ValueError):
        arrays(tmp_path, entry)
