"""Paired correctness counts from real saved toy logits, not a model-quality test."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_spatial_orders as comparison
from array_evidence_audit import array_identity, digest


def campaign(root, name, predictions):
    directory = root / name
    directory.mkdir()
    labels = np.array([0, 1, 1])
    cases = []
    for case, predicted in predictions.items():
        logits = np.eye(3, dtype=np.float32)[predicted]
        path = directory / f"{case}.npz"
        np.savez(path, labels=labels, logits=logits)
        correct = int(np.count_nonzero(np.array(predicted) == labels))
        cases.append(
            dict(
                case=case,
                arrays=str(path.relative_to(root)),
                arrays_sha256=digest(path),
                metrics=dict(
                    top1_correct=correct,
                    top1_reference_agreement=correct,
                    logit_relative_l2=0,
                ),
                calls=[],
                whole_model_mathematical_mac_skip_fraction=0,
                totals=dict(logical_code_bytes=0),
                logits_identity=array_identity(logits),
            )
        )
    report = dict(
        status="complete",
        native_after_matches_bytes=True,
        settings=dict(product_oracle="cpu-int8"),
        dataset=dict(
            manifest=[dict(sha256=x) for x in ("a", "b", "c")], preprocessing={}
        ),
        weights={},
        geometry={},
        experiments=dict(commit="toy-fixture"),
        cases=cases,
    )
    path = directory / "report.json"
    path.write_text(json.dumps(report))
    return path


def test_direct_five_comparison_preserves_identity_and_reports_paired_changes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    reference = campaign(tmp_path, "reference", dict(native=[0, 1, 1], pot6=[0, 0, 1]))
    probe = campaign(
        tmp_path,
        "probe",
        dict(native=[0, 1, 1], pot5=[1, 1, 1], **{"energy-t4": [1, 1, 0]}),
    )
    result = comparison.compare([probe], reference)
    assert len(result["input_sets"]) == 1 and len(result["rows"]) == 4
    candidate = next(row for row in result["rows"] if row["case"] == "energy-t4")
    assert candidate["correct_gained_vs_pot5"] == 0
    assert candidate["correct_lost_vs_pot5"] == 1
    assert candidate["pot5_agreement"] == 2
    assert candidate["correct_gained_vs_pot6"] == 1
    assert candidate["correct_lost_vs_pot6"] == 2
    legacy = comparison.compare([], reference)
    assert all("pot5_agreement" not in row for row in legacy["rows"])
