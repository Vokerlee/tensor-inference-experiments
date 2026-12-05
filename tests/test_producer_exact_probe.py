"""Exercise previous-report replay through the actual probe entry point."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_producer_exact_winograd as probe
from array_evidence_audit import digest
from producer_exact_controls import same_code_controls
from producer_exact_winograd import prepare_source


def test_previous_report_survives_group_checks_and_detects_changed_case(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(16)
    patches = rng.normal(size=(1, 129, 6, 6)).astype(np.float32)
    weights = rng.normal(size=(3, 129, 3, 3)).astype(np.float32)
    controls, _ = same_code_controls(prepare_source(patches), weights, None)
    reference = controls["producer-float"]["output"]
    identity = dict(
        capture="tiny",
        layer="conv",
        source_arrays_sha256="source",
        weight_fp32_sha256="weights",
        bias_fp32_sha256="none",
    )
    work = tmp_path / "work.json"
    work.write_text("{}")
    precision = tmp_path / "precision.json"
    precision.write_text(
        json.dumps(
            dict(
                status="complete",
                source_report="work.json",
                source_report_sha256=digest(work),
                operators=[dict(**identity, cases=[])],
            )
        )
    )
    post = tmp_path / "post.json"
    post.write_text(
        json.dumps(
            dict(
                status="complete",
                precision_report="precision.json",
                precision_report_sha256=digest(precision),
                operators=[
                    dict(
                        **identity,
                        cases=[
                            dict(
                                key="a32639w8",
                                metrics={},
                                groups=controls["producer-float-post32639"]["groups"],
                            )
                        ]
                    )
                ],
            )
        )
    )
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.setattr(probe, "source_provenance", lambda *a: {})
    monkeypatch.setattr(
        probe,
        "operators",
        lambda *a: iter(
            [
                (
                    identity,
                    dict(
                        patches=patches,
                        reference_fp64=reference.astype(np.float64),
                        **{"f2-bf16-output": reference}
                    ),
                    weights,
                    None,
                )
            ]
        ),
    )

    def run(name, previous=None):
        arguments = ["probe", "--post", str(post), "--output", str(tmp_path / name)]
        if previous is not None:
            arguments += ["--previous", str(previous)]
        monkeypatch.setattr(sys, "argv", arguments)
        probe.main()
        return tmp_path / name / "report.json"

    first = run("first")
    second = run("second", first)
    assert json.loads(second.read_text())["operators"][0]["previous_cases_replayed"]
    changed = json.loads(first.read_text())
    changed["operators"][0]["cases"][0]["output_identity"]["sha256"] = "changed"
    first.write_text(json.dumps(changed))
    with pytest.raises(AssertionError):
        run("corrupt", first)
