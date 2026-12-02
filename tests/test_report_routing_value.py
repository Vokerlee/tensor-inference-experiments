"""Full serialized controls bind parent evidence and all seeded random draws."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_routing_value import ROOT, generate
from routing_control_statistics import matched_choices


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def evidence(tmp_path):
    parent, campaign = tmp_path / "parent", tmp_path / "campaign"
    parent.mkdir()
    campaign.mkdir()
    raw = dict(
        baseline_error_squared=np.array([1.0, 2.0, 3.0, 4.0]),
        candidate_error_squared=np.array([2.0, 1.0, 6.0, 2.0]),
        baseline_vectors=np.full(4, 64),
        candidate_vectors=np.full(4, 46),
        wide=np.ones(4, bool),
        old=np.array([True, False, True, False]),
    )
    np.savez_compressed(parent / "policies.npz", **raw)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    source = dict(
        experiments=dict(commit=commit, dirty=False),
        status="complete",
        source_sha256={
            "routing_control_statistics.py": digest(
                ROOT / "scripts/routing_control_statistics.py"
            )
        },
    )
    metadata = dict(mask="old", rank=1, format="pot", estimated_ratio_limit=1)
    original = {
        **source,
        "kind": "paired-error-observer-probe",
        "policy_arrays": dict(
            arrays="policies.npz", arrays_sha256=digest(parent / "policies.npz")
        ),
        "policies": [metadata],
        "operators": [
            dict(
                operator=i,
                layer=f"conv{i}",
                narrow_control=False,
                families=[dict(regions=2)],
                baseline_vectors_per_region=64,
                candidate_vectors_per_region=46,
            )
            for i in range(2)
        ],
    }
    (parent / "report.json").write_text(json.dumps(original))
    audit = tmp_path / "parent-audit.json"
    audit.write_text(
        json.dumps(
            dict(
                status="pass",
                source_commit=commit,
                campaign_report_sha256=digest(parent / "report.json"),
            )
        )
    )
    label = "legacy-old"
    seed = (
        7 + int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")
    ) % (1 << 64)
    summary, draws, strata = matched_choices(
        raw["baseline_error_squared"],
        raw["candidate_error_squared"],
        raw["old"],
        [0, 2, 4],
        trials=64,
        seed=seed,
    )
    data = {
        **raw,
        label: raw["old"].copy(),
        "random_sse_" + label: draws,
        "offsets": np.array([0, 2, 4]),
    }
    report = {
        **source,
        "kind": "frozen-routing-value-controls",
        "parent_report_sha256": digest(parent / "report.json"),
        "parent_audit_sha256": digest(audit),
        "arrays": "arrays.npz",
        "integer_source_rows": [],
        "settings": dict(
            trials=64,
            seed=7,
            integer_margins=[0.75, 0.9, 1, 1.25, 2],
            integer_formats=[],
        ),
        "operators": [
            dict(
                operator=i,
                layer=f"conv{i}",
                narrow_control=False,
                first=2 * i,
                last=2 * i + 2,
            )
            for i in range(2)
        ],
        "policies": [
            {
                **summary,
                "strata": strata,
                "label": label,
                "origin": "paired-parent",
                "rank": 1,
                "format": "pot",
                "margin": 1,
                "parent_mask": "old",
                "accepted_regions": 2,
                "nominal_dense_vectors": 220,
            }
        ],
    }

    def save():
        np.savez_compressed(campaign / "arrays.npz", **data)
        report["arrays_sha256"] = digest(campaign / "arrays.npz")
        (campaign / "report.json").write_text(json.dumps(report))

    save()
    return campaign, parent, audit, tmp_path / "audit", report, data, save


def test_complete_serialized_control_is_independently_verified(evidence):
    campaign, parent, audit, output, _, _, _ = evidence
    summary = generate(campaign, parent, audit, output)
    assert (
        summary["policies_checked"] == 1 and summary["conditional_draws_checked"] == 64
    )
    assert summary["operator_policy_strata_checked"] == 2


@pytest.mark.parametrize("mutation", ["draw", "count", "parent"])
def test_full_reader_rejects_false_draws_counts_or_parent_binding(evidence, mutation):
    campaign, parent, audit, output, report, data, save = evidence
    if mutation == "draw":
        data["random_sse_legacy-old"][0] += 1
    elif mutation == "count":
        report["policies"][0]["accepted_regions"] += 1
    else:
        report["parent_audit_sha256"] = "0" * 64
    save()
    with pytest.raises(ValueError):
        generate(campaign, parent, audit, output)


def test_complete_auditor_imports_without_torch_or_producer_modules():
    code = "import sys;sys.path.insert(0,sys.argv[1]);import report_routing_value;assert not any(k in sys.modules for k in ('torch','probe_routing_value','routing_control_statistics','routing_value_inputs'))"
    subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts")], check=True)
