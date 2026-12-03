"""Reject duplicate calls and mismatched completed parent evidence."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from projection_observer_evidence import indexed_calls, native_inputs


def write(directory, report):
    directory.mkdir(exist_ok=True)
    (directory / "report.json").write_text(json.dumps(report))


def test_duplicate_calls_cannot_disappear_in_a_dictionary():
    entry = {"checkpoint_key": "receiver", "step": 0}
    with pytest.raises(ValueError, match="unique"):
        indexed_calls({"calls": [entry, entry.copy()]})


def test_audit_must_bind_both_current_complete_parents(tmp_path):
    capture, probe, audit = (tmp_path / name for name in ("capture", "probe", "audit"))
    calls = [{"checkpoint_key": "receiver", "step": 0}]
    write(
        capture,
        {"status": "complete", "native_repeat_matches_bytes": True, "calls": calls},
    )
    write(
        probe,
        {
            "status": "complete",
            "calls": calls,
            "weights": [{"checkpoint_key": "receiver"}],
            "capture_report_sha256": digest(capture / "report.json"),
            "settings": {"k_group": 256, "n_panel": 128},
        },
    )
    checked = {
        "status": "complete",
        "capture_report_sha256": digest(capture / "report.json"),
        "probe_report_sha256": digest(probe / "report.json"),
    }
    write(audit, checked)
    native_inputs(capture, probe, audit)
    checked["probe_report_sha256"] = "0" * 64
    write(audit, checked)
    with pytest.raises(ValueError, match="probe parent"):
        native_inputs(capture, probe, audit)


def test_matching_report_hashes_do_not_substitute_for_matching_call_coverage(tmp_path):
    capture, probe, audit = (tmp_path / name for name in ("capture", "probe", "audit"))
    write(
        capture,
        {
            "status": "complete",
            "native_repeat_matches_bytes": True,
            "calls": [{"checkpoint_key": "receiver", "step": 0}],
        },
    )
    write(
        probe,
        {
            "status": "complete",
            "capture_report_sha256": digest(capture / "report.json"),
            "calls": [{"checkpoint_key": "receiver", "step": 1}],
        },
    )
    write(
        audit,
        {
            "status": "complete",
            "capture_report_sha256": digest(capture / "report.json"),
            "probe_report_sha256": digest(probe / "report.json"),
        },
    )
    with pytest.raises(ValueError, match="inventories differ"):
        native_inputs(capture, probe, audit)
