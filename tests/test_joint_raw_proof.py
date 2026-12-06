from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_joint_raw_winograd as probe
from array_evidence_audit import digest


@pytest.fixture
def linked_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    (tmp_path / "scripts").mkdir()
    helper = tmp_path / "scripts/raw_winograd_column_cache.py"
    helper.write_text("frozen arithmetic source")
    source_path = tmp_path / "source.json"
    originals, checked = [], []
    for layer in range(48):
        identity = dict(
            capture="one",
            layer=str(layer),
            source_arrays_sha256="input",
            weight_fp32_sha256="weights",
            bias_fp32_sha256="bias",
        )
        originals.append(
            dict(
                **identity,
                frontends=[
                    dict(
                        key="fp32-direct",
                        groups=[
                            dict(channel_start=0, source_codes=dict(shape=[16, 3, 5]))
                        ],
                    )
                ]
            )
        )
        rows = [
            dict(
                channel_start=0,
                coordinate=i,
                column=j,
                codes=dict(dtype="|i1", shape=[3, 5], sha256="code"),
                steps=dict(dtype="<f4", shape=[3], sha256="step"),
                workspace_bytes=40,
                retained_code_bytes=5,
                retained_scale_bytes=4,
                code_bytes=15,
                scale_bytes=12,
            )
            for i in range(4)
            for j in range(4)
        ]
        checked.append(dict(**identity, columns=rows))
    source = dict(operators=originals)
    source_path.write_text(json.dumps(source))
    proof = dict(
        status="complete",
        experiments=dict(dirty=False),
        preparation="coordinate-stream",
        source_report_sha256=digest(source_path),
        source_sha256={helper.name: digest(helper)},
        operators=checked,
        source_code_values_checked=48 * 16 * 15,
        columns=48 * 16,
    )
    return source, source_path, proof, tmp_path / "proof.json"


def test_stream_gate_covers_each_coordinate_and_charged_producer_state(linked_reports):
    source, source_path, proof, path = linked_reports
    path.write_text(json.dumps(proof))
    check = probe.verify_stream(source, source_path, path)
    assert check["checked_values"] == 48 * 16 * 15
    assert check["checked_coordinates"] == 48 * 16


@pytest.mark.parametrize(
    "mutation", ("duplicate", "scale", "source", "helper", "partial")
)
def test_stream_gate_rejects_broken_linkage_or_coverage(linked_reports, mutation):
    source, source_path, proof, path = linked_reports
    proof = deepcopy(proof)
    if mutation == "duplicate":
        proof["operators"][0]["columns"][1] = proof["operators"][0]["columns"][0]
    elif mutation == "scale":
        proof["operators"][0]["columns"][0]["retained_scale_bytes"] = 0
    elif mutation == "source":
        proof["source_report_sha256"] = "changed"
    elif mutation == "helper":
        proof["source_sha256"] = {}
    else:
        proof["status"] = "running"
    path.write_text(json.dumps(proof))
    with pytest.raises((AssertionError, KeyError)):
        probe.verify_stream(source, source_path, path)
