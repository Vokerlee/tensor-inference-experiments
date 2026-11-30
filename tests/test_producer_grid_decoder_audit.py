"""A global dirty flag never substitutes for checking the executed source hashes."""

import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_producer_grid_decoder import NUMERICAL_FILES, verify_snapshot


def test_hash_check_preserves_dirty_flag_and_rejects_changed_or_missing_source():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report = {"experiments": {"commit": commit, "dirty": True}, "source_sha256": {}}
    for name in NUMERICAL_FILES:
        data = subprocess.check_output(["git", "show", f"{commit}:scripts/{name}"], cwd=ROOT)
        report["source_sha256"][name] = hashlib.sha256(data).hexdigest()
    checked = verify_snapshot(report, commit)
    assert checked["recorded_revision"]["dirty"] is True
    report["source_sha256"][NUMERICAL_FILES[0]] = "0" * 64
    with pytest.raises(ValueError, match="differs"):
        verify_snapshot(report, commit)
    report["source_sha256"].pop(NUMERICAL_FILES[0])
    with pytest.raises(ValueError, match="incomplete"):
        verify_snapshot(report, commit)
