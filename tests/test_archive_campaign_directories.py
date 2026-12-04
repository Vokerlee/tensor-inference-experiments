"""Restore original campaign states, deduplicated containers and real inputs."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from archive_campaign_directories import create
from archive_selective_reference_evidence import restore, verify_all


def test_hardlinked_completed_capsule_avoids_another_attachment_allocation(tmp_path):
    root = tmp_path / "results"
    campaign = root / "example"
    campaign.mkdir(parents=True)
    report = campaign / "report.json"
    report.write_text(json.dumps({"status": "running"}))
    source = campaign / "first.npz"
    source.write_bytes(b"immutable-evidence")
    capsule = tmp_path / "capsule"
    with pytest.raises(ValueError, match="completed evidence"):
        create(root, [campaign], capsule, hardlink_files=True)
    assert not capsule.exists()
    report.write_text(json.dumps({"status": "complete"}))
    assert create(root, [campaign], capsule, hardlink_files=True) == (1, 1)
    linked = capsule / "example/first.npz"
    assert source.samefile(linked) and source.stat().st_nlink == 2
    assert linked.read_bytes() == b"immutable-evidence"


def test_snapshot_restores_interrupted_campaign_and_real_input_bytes(tmp_path):
    root = tmp_path / "results"
    campaign = root / "example"
    campaign.mkdir(parents=True)
    report = {
        "status": "running",
        "cases": [{"status": "complete"}, {"status": "running"}],
    }
    (campaign / "report.json").write_text(json.dumps(report))
    (campaign / "input.rgb").write_bytes(b"real-input-bytes")
    (campaign / "first.npz").write_bytes(b"same-output")
    (campaign / "second.npz").write_bytes(b"same-output")
    archive = tmp_path / "archive"
    assert create(root, [campaign], archive) == (1, 3)
    output = tmp_path / "restored"
    restore(archive, output)
    assert json.loads((output / "example/report.json").read_text()) == report
    assert (output / "example/input.rgb").read_bytes() == b"real-input-bytes"
    assert (output / "example/second.npz").read_bytes() == b"same-output"
    evidence = json.loads((archive / "evidence.json").read_text())
    assert len({row["archive"] for row in evidence["files"]}) == 2
    (archive / "example/input.rgb").write_bytes(b"bad")
    with pytest.raises(ValueError, match="evidence changed"):
        verify_all(archive)
