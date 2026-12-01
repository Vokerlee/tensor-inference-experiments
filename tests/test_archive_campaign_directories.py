"""Restore original campaign states, deduplicated containers and real inputs."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from archive_campaign_directories import create
from archive_selective_reference_evidence import restore, verify_all


def test_snapshot_restores_interrupted_campaign_and_real_input_bytes(tmp_path):
    root = tmp_path / "results"
    campaign = root / "example"
    campaign.mkdir(parents=True)
    report = {"status": "running", "cases": [{"status": "complete"}, {"status": "running"}]}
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
