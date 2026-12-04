"""Independent holdout checks reject refreshed raw files with identical pixels."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from audit_holdout import check


def test_parent_binding_and_decoded_pixel_disjointness(tmp_path):
    parent = tmp_path / "prior"
    parent.mkdir()
    old = {
        "path": "first.jpg",
        "sha256": "first-file",
        "processed_identity": {"sha256": "first-pixels"},
    }
    (parent / "report.json").write_text(
        json.dumps({"status": "complete", "dataset": {"manifest": [old]}})
    )
    current = {
        "path": "next.jpg",
        "sha256": "next-file",
        "processed_identity": {"sha256": "next-pixels"},
    }
    record = {
        "dataset": {
            "manifest": [current],
            "disjoint_from": {
                "campaign": "prior",
                "report_sha256": digest(parent / "report.json"),
                "reference_images": 1,
                "overlap_paths_or_file_hashes": 0,
                "overlap_processed_hashes": 0,
            },
        }
    }
    assert check(record, tmp_path)["overlap_counts"] == {
        "paths": 0,
        "file_hashes": 0,
        "processed_hashes": 0,
    }
    current["processed_identity"]["sha256"] = "first-pixels"
    with pytest.raises(ValueError, match="overlaps"):
        check(record, tmp_path)
    current["processed_identity"]["sha256"] = "next-pixels"
    record["dataset"]["disjoint_from"]["report_sha256"] = "other"
    with pytest.raises(ValueError, match="identity differs"):
        check(record, tmp_path)
