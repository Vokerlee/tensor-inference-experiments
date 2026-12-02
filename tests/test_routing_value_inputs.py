"""Frozen-control input readers bind audits, array bytes and dense-work strata."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from routing_value_inputs import ROOT, checked_arrays, common_energy, paired_inputs


@pytest.fixture
def campaign(tmp_path):
    arrays = dict(
        baseline_error_squared=np.ones(4),
        candidate_error_squared=np.full(4, 2.0),
        baseline_vectors=np.array([64, 64, 36, 36]),
        candidate_vectors=np.full(4, 46),
        wide=np.array([True, True, False, False]),
        policy=np.array([True, False, False, False]),
    )
    np.savez_compressed(tmp_path / "policies.npz", **arrays)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    report = dict(
        kind="paired-error-observer-probe",
        status="complete",
        experiments=dict(commit=commit, dirty=False),
        source_sha256={
            "routing_control_statistics.py": sha(
                ROOT / "scripts/routing_control_statistics.py"
            )
        },
        policy_arrays=dict(
            arrays="policies.npz", arrays_sha256=sha(tmp_path / "policies.npz")
        ),
        policies=[dict(mask="policy")],
        operators=[
            dict(
                families=[dict(regions=2)],
                baseline_vectors_per_region=b,
                candidate_vectors_per_region=46,
                narrow_control=narrow,
            )
            for b, narrow in [(64, False), (36, True)]
        ],
    )

    def save():
        (tmp_path / "report.json").write_text(json.dumps(report))
        (tmp_path / "audit.json").write_text(
            json.dumps(
                dict(
                    status="pass",
                    campaign_report_sha256=sha(tmp_path / "report.json"),
                    source_commit=commit,
                )
            )
        )

    save()
    return tmp_path, report, arrays, save


def test_audited_inputs_expose_complete_strata_and_reject_changed_bytes(campaign):
    directory, _, _, _ = campaign
    _, arrays, offsets = paired_inputs(directory, directory / "audit.json")
    assert offsets.tolist() == [0, 2, 4]
    assert arrays["policy"].sum() == 1
    with (directory / "policies.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="unchanged"):
        paired_inputs(directory, directory / "audit.json")


def test_rejects_mismatched_audit_and_nonconstant_dense_work(campaign):
    directory, report, arrays, save = campaign
    report["status"] = "running"
    (directory / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="audit"):
        paired_inputs(directory, directory / "audit.json")
    report["status"] = "complete"
    arrays["baseline_vectors"][1] = 63
    np.savez_compressed(directory / "policies.npz", **arrays)
    report["policy_arrays"]["arrays_sha256"] = hashlib.sha256(
        (directory / "policies.npz").read_bytes()
    ).hexdigest()
    save()
    with pytest.raises(ValueError, match="constant nominal dense work"):
        paired_inputs(directory, directory / "audit.json")


def test_source_paths_cannot_escape_the_campaign(campaign):
    directory, report, _, _ = campaign
    for path in ["../policies.npz", str((directory / "policies.npz").resolve())]:
        with pytest.raises(ValueError, match="contained"):
            checked_arrays(directory, path, report["policy_arrays"]["arrays_sha256"])


def test_current_cpu_plane_aggregation_preserves_f2_subtile_order():
    energy = np.arange(16 * 12, dtype=np.float32).reshape(16, 12)
    inverse = np.arange(1, 17, dtype=np.float64) / 16
    actual = common_energy(energy, inverse, 3, 4)
    exact = (energy.astype(np.float64) * inverse[:, None]).sum(0).reshape(4, 3).sum(0)
    assert actual.dtype == np.float32 and np.array_equal(actual, exact)
    with pytest.raises(ValueError):
        common_energy(energy[:, :11], inverse, 3, 4)
