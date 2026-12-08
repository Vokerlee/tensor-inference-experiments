"""Bounded prefix loading matches full NPZ reads and rejects ambiguous formats."""

from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from numpy_archive_prefix import read_prefix


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int8])
def test_prefix_words_match_full_read_without_retaining_its_array(
    tmp_path, compressed, dtype
):
    original = np.arange(600, dtype=dtype).reshape(10, 3, 4, 5)
    path = tmp_path / "arrays.npz"
    (np.savez_compressed if compressed else np.savez)(path, patches=original)
    actual, record = read_prefix(path, "patches", 2)
    assert actual.tobytes() == original[:2].tobytes()
    assert actual.flags.owndata and actual.flags.c_contiguous
    assert record["prefix_payload_bytes"] * 5 == record["full_payload_bytes"]
    assert record["whole_payload_validated"] is False


@pytest.mark.parametrize("rows", [0, -1, True, 11])
def test_invalid_prefix_length_rejects(tmp_path, rows):
    path = tmp_path / "arrays.npz"
    np.savez(path, patches=np.arange(10))
    with pytest.raises(ValueError):
        read_prefix(path, "patches", rows)


@pytest.mark.parametrize(
    "values", [np.array([object()]), np.asfortranarray(np.ones((4, 4))), np.ones(())]
)
def test_object_scalar_and_fortran_members_reject(tmp_path, values):
    path = tmp_path / "arrays.npz"
    np.savez(path, patches=values)
    with pytest.raises(ValueError):
        read_prefix(path, "patches", 1)


def test_duplicate_member_and_false_header_size_reject(tmp_path):
    buffer = BytesIO()
    np.lib.format.write_array(buffer, np.arange(12).reshape(3, 4))
    path = tmp_path / "arrays.npz"
    with ZipFile(path, "w") as archive:
        archive.writestr("patches.npy", buffer.getvalue() + b"extra")
    with pytest.raises(ValueError):
        read_prefix(path, "patches", 1)
    with ZipFile(path, "w") as archive:
        archive.writestr("patches.npy", buffer.getvalue())
        with pytest.warns(UserWarning):
            archive.writestr("patches.npy", buffer.getvalue())
    with pytest.raises(ValueError):
        read_prefix(path, "patches", 1)
