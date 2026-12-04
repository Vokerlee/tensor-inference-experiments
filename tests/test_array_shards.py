"""Complete chunk restoration, integrity and duplicate-key failure checks."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from array_shards import ArrayShardWriter
from projection_probe_data import arrays


def test_shards_restore_unique_arrays_and_reject_rehashed_duplicate_keys(tmp_path):
    path = tmp_path / "main.npz"
    np.savez_compressed(path, logits=np.ones(3, dtype=np.float32))
    record = {"arrays": path.name, "arrays_sha256": digest(path)}
    writer = ArrayShardWriter(tmp_path, "fine8")
    for i in range(2):
        values = {f"source_{i}": np.arange(128, dtype=np.int16)}
        writer.flush(values)
        assert not values
    record["array_shards"] = writer.descriptors
    restored = arrays(tmp_path, record)
    assert set(restored) == {"logits", "source_0", "source_1"}
    assert np.array_equal(restored["source_1"], np.arange(128, dtype=np.int16))
    duplicate = tmp_path / record["array_shards"][1]["arrays"]
    np.savez_compressed(duplicate, source_0=np.ones(3))
    with pytest.raises(ValueError, match="container changed"):
        arrays(tmp_path, record)
    record["array_shards"][1]["arrays_sha256"] = digest(duplicate)
    with pytest.raises(ValueError, match="duplicate array key"):
        arrays(tmp_path, record)


def test_failed_oversized_shard_keeps_input_and_written_evidence(tmp_path):
    writer = ArrayShardWriter(tmp_path, "example", maximum_bytes=32)
    values = {"trace": np.arange(100)}
    with pytest.raises(ValueError, match="artifact limit"):
        writer.flush(values)
    assert values and not writer.descriptors
    assert (tmp_path / "example-sources-000.npz").is_file()
