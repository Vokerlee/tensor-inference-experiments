from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_raw_winograd_retention as probe
from array_evidence_audit import digest


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    (tmp_path / "scripts").mkdir()
    for name in ("winograd_online_scatter.py", "raw_winograd_receiver.py"):
        (tmp_path / "scripts" / name).write_text("source binding fixture\n")
    source = dict(operators=[])
    checks = []
    for i in range(48):
        identity = dict(
            capture=i // 24,
            layer=f"layer{i % 24}",
            source_arrays_sha256="source",
            weight_fp32_sha256="weight",
            bias_fp32_sha256=None,
        )
        output = dict(dtype="<f4", shape=[1, 129, 4, 4], sha256=f"output{i}")
        source["operators"].append(
            dict(
                **identity,
                weight_shape=[129, 257, 3, 3],
                cases=[dict(key="fp32-horizontal/scatter", output_identity=output)],
                frontends=[
                    dict(
                        key="fp32-horizontal",
                        groups=[
                            dict(source_codes=dict(shape=[16, 4, 256])),
                            dict(source_codes=dict(shape=[16, 4, 1])),
                        ],
                        receiver=dict(early_inverse_logical_scalar_additions=100),
                    )
                ],
            )
        )
        checks.append(
            dict(
                **identity,
                output_identity=deepcopy(output),
                per_panel_retained_bytes=[24 * 4 * 128, 24 * 4],
                maximum_retired_vector_bytes=512,
                vector_retirements=2 * 16 * 4 * 2,
                scalar_additions=100,
            )
        )
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(source))
    proof = dict(
        status="complete",
        experiments=dict(dirty=False),
        source_report_sha256=digest(source_path),
        source_sha256={
            name: digest(tmp_path / "scripts" / name)
            for name in ("winograd_online_scatter.py", "raw_winograd_receiver.py")
        },
        operators=checks,
    )
    return source, source_path, proof, tmp_path / "proof.json"


def test_complete_linked_retirement_evidence_accepts_only_matching_source_code(
    tmp_path, monkeypatch
):
    source, source_path, proof, path = fixture(tmp_path, monkeypatch)
    path.write_text(json.dumps(proof))
    assert probe.verify_retirement(source, source_path, path)["sha256"] == digest(path)
    (tmp_path / "scripts/raw_winograd_receiver.py").write_text("changed\n")
    with pytest.raises(AssertionError):
        probe.verify_retirement(source, source_path, path)


@pytest.mark.parametrize(
    "mutation", ["status", "coverage", "input", "output", "storage", "arithmetic"]
)
def test_incomplete_or_mismatched_retirement_evidence_is_rejected(
    tmp_path, monkeypatch, mutation
):
    source, source_path, proof, path = fixture(tmp_path, monkeypatch)
    if mutation == "status":
        proof["status"] = "running"
    elif mutation == "coverage":
        proof["operators"].pop()
    elif mutation == "input":
        proof["source_report_sha256"] = "other"
    elif mutation == "output":
        proof["operators"][0]["output_identity"]["sha256"] = "other"
    elif mutation == "storage":
        proof["operators"][0]["per_panel_retained_bytes"][0] -= 512
    else:
        proof["operators"][0]["scalar_additions"] += 1
    path.write_text(json.dumps(proof))
    with pytest.raises(AssertionError):
        probe.verify_retirement(source, source_path, path)
