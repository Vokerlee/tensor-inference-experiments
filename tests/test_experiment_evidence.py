"""Shared evidence helpers preserve output and reject dirty source provenance."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_evidence import (
    checkpoint_hashes,
    complete_report,
    local_checkpoint,
    save_report,
    source_provenance,
)


def test_nonfinite_report_does_not_replace_previous_evidence(tmp_path):
    path = tmp_path / "report.json"
    save_report(path, {"status": "complete", "count": 7})
    assert complete_report(tmp_path)["count"] == 7
    with pytest.raises(ValueError):
        save_report(path, {"count": float("nan")})
    assert json.loads(path.read_text())["count"] == 7
    assert not path.with_suffix(".tmp").exists()


def test_source_provenance_rejects_uncommitted_source_and_unsafe_names(tmp_path):
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=tmp_path, stderr=subprocess.DEVNULL
        )

    git("init", "-q")
    (tmp_path / "scripts").mkdir()
    source = tmp_path / "scripts/example.py"
    source.write_text("value = 7\n")
    git("add", ".")
    git(
        "-c",
        "user.name=Evidence Test",
        "-c",
        "user.email=evidence@example.invalid",
        "commit",
        "-qm",
        "initial",
    )
    record = source_provenance(tmp_path, [source.name])
    assert record["experiments"]["commit"] == git("rev-parse", "HEAD").decode().strip()
    with pytest.raises(ValueError):
        source_provenance(tmp_path, ["../example.py"])
    source.write_text("value = 8\n")
    with pytest.raises(ValueError):
        source_provenance(tmp_path, [source.name])


def test_checkpoint_resolution_is_local_and_inventory_is_hash_bound(tmp_path):
    directory = tmp_path / "checkpoint"
    with pytest.raises(ValueError):
        local_checkpoint("owner/model", "revision", directory)
    (directory / "weights").mkdir(parents=True)
    value = directory / "weights/one.bin"
    value.write_bytes(b"first")
    assert local_checkpoint("owner/model", "revision", directory) == directory
    first = checkpoint_hashes(directory, ["weights"])
    value.write_bytes(b"second")
    assert (
        first["weights/one.bin"]
        != checkpoint_hashes(directory, ["weights"])["weights/one.bin"]
    )
    with pytest.raises(ValueError):
        checkpoint_hashes(directory, ["../weights"])
