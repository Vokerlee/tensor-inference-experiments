import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from bounded_bf16_parameters import Parameters


def checkpoint(tmp_path, *, dtype="BF16", truncate=0, filename="part.safetensors"):
    values = np.arange(-12, 12, dtype=np.float32).reshape(6, 4)
    payload = (values.view(np.uint32) >> 16).astype("<u2").tobytes()
    header = json.dumps(
        {"weight": dict(dtype=dtype, shape=[6, 4], data_offsets=[0, len(payload)])}
    ).encode()
    shard = tmp_path / "part.safetensors"
    shard.write_bytes(
        struct.pack("<Q", len(header)) + header + payload[: len(payload) - truncate]
    )
    index = tmp_path / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"weight": filename}}))
    return Parameters(tmp_path, index_sha256=digest(index)), values, shard


def test_streamed_rows_match_entire_tensor_hash_and_linear_reference(tmp_path):
    reader, expected, _ = checkpoint(tmp_path)
    tensor = reader.tensor("weight", shape=(6, 4))
    full_hash = hashlib.sha256()
    source = np.array([[1, -2, 3, 0.5], [-1, 0.25, 4, -2]], np.float64)
    parts = []
    for first in range(0, 6, 2):
        block, raw_hash = reader.rows(tensor, first, 2)
        np.testing.assert_array_equal(block, expected[first : first + 2])
        full_hash.update(memoryview(block).cast("B"))
        assert len(raw_hash) == 64 and not block.flags.writeable
        parts.append(source @ block.astype(np.float64).T)
    assert full_hash.hexdigest() == hashlib.sha256(expected.tobytes()).hexdigest()
    np.testing.assert_array_equal(
        np.concatenate(parts, axis=1), source @ expected.astype(np.float64).T
    )
    assert reader.payload_bytes_read == 48
    assert reader.peak_payload_block_bytes == 16


@pytest.mark.parametrize(
    "dtype,truncate,filename",
    [
        ("F32", 0, "part.safetensors"),
        ("BF16", 1, "part.safetensors"),
        ("BF16", 0, "../part.safetensors"),
    ],
)
def test_invalid_tensor_contracts_are_rejected(tmp_path, dtype, truncate, filename):
    reader, _, _ = checkpoint(
        tmp_path, dtype=dtype, truncate=truncate, filename=filename
    )
    with pytest.raises(ValueError):
        reader.tensor("weight", shape=(6, 4))


def test_changed_shard_and_invalid_row_requests_are_rejected(tmp_path):
    reader, _, shard = checkpoint(tmp_path)
    tensor = reader.tensor("weight", shape=(6, 4))
    for first, count in [(-1, 1), (0, 0), (5, 2), (0, 129)]:
        with pytest.raises(ValueError):
            reader.rows(tensor, first, count)
    shard.write_bytes(shard.read_bytes() + b"x")
    with pytest.raises(ValueError):
        reader.rows(tensor, 0, 1)


def test_original_index_hash_is_required(tmp_path):
    checkpoint(tmp_path)
    with pytest.raises(ValueError):
        Parameters(tmp_path, index_sha256="0" * 64)
