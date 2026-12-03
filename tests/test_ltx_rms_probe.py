"""Exercise zero norms, partial panels and a tampered aggregate report."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_ltx_rms_statistics as auditor
import probe_ltx_rms_statistics as producer
from array_evidence_audit import digest


def write(directory, report):
    directory.mkdir(exist_ok=True)
    (directory / "report.json").write_text(json.dumps(report))


def attachment(directory, name, **values):
    directory.mkdir(exist_ok=True)
    np.savez_compressed(directory / name, **values)
    return {"arrays": name, "arrays_sha256": digest(directory / name)}


def test_zero_norm_and_partial_panels_replay_and_wrong_totals_are_rejected(
    tmp_path, monkeypatch
):
    capture, probe, audit, evidence = (
        tmp_path / name for name in ("capture", "probe", "audit", "evidence")
    )
    call = {
        "checkpoint_key": "receiver",
        "step": 0,
        "block": 0,
        "operation": "ffn_last",
    }
    captured = attachment(
        capture,
        "call.npz",
        source_rows=np.zeros((2, 257), dtype=np.float32),
        skip_rows=np.array([[0, 0, 0, 0], [1, 2, -1, -2]], dtype=np.float32),
        gate_rows=np.ones((2, 4), dtype=np.float32),
    )
    write(
        capture,
        {
            "status": "complete",
            "native_repeat_matches_bytes": True,
            "calls": [{**call, **captured}],
        },
    )
    weight = attachment(
        probe,
        "weight.npz",
        panel_frobenius_squared=np.ones((2, 1)),
        panel_spectral_squared_upper=np.ones(1),
    )
    write(
        probe,
        {
            "status": "complete",
            "capture_report_sha256": digest(capture / "report.json"),
            "calls": [call],
            "weights": [{"checkpoint_key": "receiver", **weight}],
            "settings": {"k_group": 256, "n_panel": 128},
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
    # Numerical behavior is real; provenance transport has separate tests.
    monkeypatch.setattr(producer, "source_provenance", lambda *args: {})
    monkeypatch.setattr(auditor, "source_provenance", lambda *args: {})
    monkeypatch.setattr(auditor, "verify_source", lambda *args: None)
    producer.run(
        SimpleNamespace(
            capture=capture, probe=probe, probe_audit=audit, output=evidence, threads=1
        )
    )
    args = SimpleNamespace(
        capture=capture,
        probe=probe,
        probe_audit=audit,
        evidence=evidence,
        output=tmp_path / "checked",
    )
    auditor.run(args)
    checked = json.loads((args.output / "report.json").read_text())
    assert (
        checked["rows_checked"] == 2
        and checked["normalization_output_values_checked"] == 8
    )
    report = json.loads((evidence / "report.json").read_text())
    report["policies"]["0.05"]["producer_accepted"] = 0
    write(evidence, report)
    args.output = tmp_path / "tampered"
    with pytest.raises(ValueError, match="aggregate policy"):
        auditor.run(args)
