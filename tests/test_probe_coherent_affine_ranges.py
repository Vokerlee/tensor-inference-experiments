"""Independent reconstruction and a no-array source report fixture."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_coherent_affine_ranges as probe


def test_integer_translation_preserves_the_unshifted_grid_error():
    source = np.asarray([[0, 8, -8j, 4 - 4j]], np.complex64)
    record = probe.screen(source)
    for case in record["cases"].values():
        if "steps" not in case:
            continue
        steps = np.asarray(case["steps"], np.float64)[:, None]
        expected = np.square(np.rint(source.real / steps) * steps - source.real)
        expected += np.square(np.rint(source.imag / steps) * steps - source.imag)
        np.testing.assert_allclose(case["source_sse"], expected.sum(axis=-1))
    assert (
        record["cases"]["joint"]["steps"][0] <= record["cases"]["midpoint"]["steps"][0]
    )


def test_summary_sums_errors_without_averaging_operator_ratios():
    record = dict(
        groups=[probe.screen(np.asarray([[0, 8, -8j, 4 - 4j]], np.complex64))]
    )
    one = probe.summarize([record])
    two = probe.summarize([record, record])
    assert two["rows"] == 2 * one["rows"]
    assert two["baseline_source_sse"] == 2 * one["baseline_source_sse"]
    assert two["baseline_live_form_rows"] == 2 * one["baseline_live_form_rows"]
    assert (
        two["continuous_joint_to_midpoint_radius_quantiles"]
        == one["continuous_joint_to_midpoint_radius_quantiles"]
    )
    for method in probe.METHODS:
        assert two["methods"][method]["source_sse"] == pytest.approx(
            2 * one["methods"][method]["source_sse"]
        )
        assert (
            two["methods"][method]["maximum_scalar_checks"]
            == one["methods"][method]["maximum_scalar_checks"]
        )


def test_complete_writer_uses_existing_sources_and_saves_only_statistics(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.setattr(
        probe, "source_provenance", lambda *args: dict(source_commit="fixture")
    )
    work = tmp_path / "work.json"
    work.write_text("{}")
    parent = tmp_path / "parent.json"
    parent.write_text(
        json.dumps(
            dict(
                status="complete",
                work_report="work.json",
                work_report_sha256=probe.digest(work),
            )
        )
    )
    monkeypatch.setattr(
        probe,
        "operators",
        lambda *args: iter(
            [
                (
                    dict(capture=0, layer="fixture"),
                    dict(patches=np.ones((1, 1, 6, 6), np.float32)),
                    np.ones((1, 1, 3, 3), np.float32),
                    None,
                ),
            ]
        ),
    )
    output = tmp_path / "results" / "fixture"
    monkeypatch.setattr(
        sys, "argv", ["probe", "--parent", str(parent), "--output", str(output)]
    )
    probe.main()
    result = json.loads((output / "report.json").read_text())
    assert result["status"] == "complete"
    assert len(result["operators"]) == 1
    assert len(result["operators"][0]["groups"]) == 10
    assert result["parent_sha256"] == probe.digest(parent)
    assert {p.name for p in output.iterdir()} == {"report.json"}
