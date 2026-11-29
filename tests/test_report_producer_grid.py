"""Audit failures must survive coherent file hashes and dishonest metrics."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from activation_pilot import digest
from report_producer_grid import audit


def test_audit_rejects_fabricated_metrics_even_when_output_hash_matches(tmp_path):
    reference = tmp_path / "reference.npz"
    changed = tmp_path / "changed.npz"
    np.savez_compressed(reference, output=np.zeros((1, 2)))
    np.savez_compressed(changed, output=np.ones((1, 2)))
    report = {"status": "complete", "reference_sha256": digest(reference), "cases": [
        {"name": "f2-grid4-float", "array": changed.name, "array_sha256": digest(changed),
         "vs_original": {"rmse": 0, "mean_error": 0, "maximum_absolute_error": 0,
                         "relative_mse": None, "psnr_unit_range": None, "identical": True},
         "statistics": {}}]}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="disagrees with recorded"):
        audit(path)


def test_audit_rejects_changed_reference(tmp_path):
    reference = tmp_path / "reference.npz"
    np.savez_compressed(reference, output=np.zeros(2))
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"status": "complete", "reference_sha256": "wrong", "cases": []}))
    with pytest.raises(ValueError, match="reference array changed"):
        audit(path)
