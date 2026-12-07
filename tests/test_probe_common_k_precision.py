import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_common_k_precision import CachedParameters


def checkpoint(tmp_path):
    values = np.array([1.001, -2.004], np.float32)
    header = json.dumps(
        {"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    ).encode()
    path = tmp_path / "model.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + values.tobytes())
    return CachedParameters(path)


def test_selected_tensor_is_bf16_rounded_and_hash_bound(tmp_path):
    parameters = checkpoint(tmp_path)
    expected = np.array([1.0, -2.0], np.float32)
    checksum = hashlib.sha256(expected.tobytes()).hexdigest()
    actual = parameters.read_bf16("weight", (2,), checksum)
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="differs"):
        parameters.read_bf16("weight", (2,), "0" * 64)
    with pytest.raises(ValueError, match="layout"):
        parameters.read_bf16("weight", (1,), checksum)


def test_no_bias_is_a_verified_architecture_case(tmp_path):
    parameters = checkpoint(tmp_path)
    assert parameters.read_bf16("bias", (2,), None) is None
    with pytest.raises(ValueError, match="absent"):
        parameters.read_bf16("weight", (2,), None)
