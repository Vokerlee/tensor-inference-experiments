"""Exercise complete report writing and the extra-storage admission boundary."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from complex_winograd import ORBITS
from joint_column_storage import JointColumnContract
import probe_first_write_control as probe


def selected():
    groups = (
        tuple(
            tuple((True,) for _ in range(1 if pair == (i, j) else 3))
            for i, j, pair in ORBITS
        ),
    )
    return dict(
        layer="one",
        batch_start=0,
        panel_start=0,
        rows=1,
        outputs=7,
        array_vectors=46,
        groups=groups,
        cohort_plan=JointColumnContract().plan(channels=32, outputs=7, regions=1),
    )


def test_extra_predicates_are_not_hidden_in_original_admission():
    witness = selected()
    plan = witness["cohort_plan"]
    plan["inventory"]["result_peak_bytes"] = (
        plan["settings"]["memory"]["result_bytes"] - 1
    )
    variants = probe.compare_service(witness)["variants"]
    assert variants[0]["fits_recorded_cohort_with_extra_predicates"]
    assert all(
        not c["fits_recorded_cohort_with_extra_predicates"] for c in variants[1:]
    )
    assert variants[0]["initialization_slots"] == 36
    assert all(c["initialization_slots"] == 0 for c in variants[1:])
    assert all(c["fixed_return_vectors"] == 46 for c in variants)
    assert [c["extra_predicate_register_bytes"] for c in variants] == [0, 512, 512]


def test_mismatched_engine_capability_is_rejected():
    witness = selected()
    witness["cohort_plan"]["settings"]["row_engines"] = 8
    with pytest.raises(ValueError, match="matched"):
        probe.compare_service(witness)


def test_full_probe_writes_complete_hash_bound_statistics(tmp_path, monkeypatch):
    source = tmp_path / "current.json"
    source.write_text(json.dumps(dict(status="complete")))
    work = tmp_path / "work.json"
    work.write_text("{}")
    parent = tmp_path / "parent.json"
    parent.write_text(
        json.dumps(
            dict(
                status="complete",
                work_report="work.json",
                work_report_sha256=digest(work),
            )
        )
    )
    patches = np.zeros((1, 1, 6, 6), np.float32)
    data = dict(patches=patches, reference_fp64=np.zeros((1, 1, 4, 4), np.float64))
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.setattr(
        probe,
        "source_provenance",
        lambda *args: dict(source_sha256={"source.py": "pinned"}),
    )
    monkeypatch.setattr(
        probe,
        "operators",
        lambda *args: iter(
            [(dict(layer="one"), data, np.zeros((1, 1, 3, 3), np.float32), None)]
        ),
    )
    monkeypatch.setattr(probe, "audit", lambda *args: dict(checked="separately"))
    monkeypatch.setattr(probe, "select", lambda *args, **kwargs: [selected()])
    out = tmp_path / "results/first-write"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--parent",
            str(parent),
            "--current",
            str(source),
            "--output",
            str(out),
        ],
    )
    probe.main()
    report = json.loads((out / "report.json").read_text())
    assert report["status"] == "complete" and report["source_sha256"] == {
        "source.py": "pinned"
    }
    assert report["current_sha256"] == digest(source)
    assert len(report["operators"]) == len(report["witnesses"]) == 1
    assert [c["format"] for c in report["operators"][0]["cases"]] == [
        "fp32",
        "fp16",
        "bf16",
    ]
    assert all(
        c["words_codes_scales_and_other_work_exact"]
        for c in report["operators"][0]["cases"]
    )
    assert len(report["witnesses"][0]["variants"]) == 3
