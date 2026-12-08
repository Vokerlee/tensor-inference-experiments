"""Matched profile aggregation and a statistics-only command fixture."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import profile_packed_complex_storage as profile
from convolution_residency import Context
from test_packed_complex_contexts import fixture


def campaign_fixture(tmp_path, monkeypatch):
    records, calls = fixture()
    contexts = []
    for panel in records[0]["groups"][0]["panels"]:
        order = 0
        for orbit, weight in zip(
            records[0]["groups"][0]["orbits"], panel["orbits"], strict=True
        ):
            for support, active in zip(
                orbit["code_support"], weight["weight_support"], strict=True
            ):
                contexts.append(
                    Context(
                        panel["panel_start"],
                        0,
                        order,
                        128,
                        min(128, 129 - panel["panel_start"]),
                        np.asarray(support, np.uint8) * active,
                    )
                )
                order += 1
    source = tmp_path / "campaign.json"
    source.write_text("{}")
    for record in records:
        record["case"] = "fixture"
    (tmp_path / "headers.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    monkeypatch.setattr(
        profile,
        "read_campaign",
        lambda *args: (
            dict(headers="headers.jsonl"),
            dict(fixture=dict(calls=calls, contexts=dict(x=tuple(contexts)))),
        ),
    )
    return profile.profile(source, "fixture"), records, calls


def test_profile_preserves_static_baseline_and_exact_new_vector_totals(
    tmp_path, monkeypatch
):
    result, _, _ = campaign_fixture(tmp_path, monkeypatch)
    assert result["totals"]["baseline"]["array_vectors"] == 164
    assert result["totals"]["packed-keep-prefix"]["array_vectors"] == 144
    assert result["totals"]["packed-direct-components"]["array_vectors"] == 144
    assert (
        result["deltas"]["packed-direct-components"][
            "ordinary_fixed_return_capacity_bytes"
        ]
        == -20 * 512
    )
    assert (
        result["layers"][0]["cases"]["packed-direct-components"]["inventory"]["result"][
            "raw_prefix_bytes"
        ]
        == 0
    )
    assert (
        result["layers"][0]["cases"]["baseline"]["prepared_code_bytes"]
        < result["layers"][0]["cases"]["packed-direct-components"][
            "prepared_code_bytes"
        ]
    )


def test_command_records_all_six_inventory_scenarios_without_tensor_outputs(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(profile, "ROOT", tmp_path)
    source = tmp_path / "campaign.json"
    source.write_text("{}")
    output = tmp_path / "results" / "fixture"
    monkeypatch.setattr(
        profile,
        "source_provenance",
        lambda *args: dict(experiments=dict(commit="fixture", dirty=False)),
    )
    monkeypatch.setattr(
        profile, "profile", lambda *args, **kwargs: dict(contract=kwargs, totals={})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "profile",
            "--campaign",
            str(source),
            "--label",
            "fixture",
            "--output",
            str(output),
        ],
    )
    profile.main()
    result = json.loads((output / "report.json").read_text())
    assert result["status"] == "complete" and len(result["cases"]) == 6
    assert {p.name for p in output.iterdir()} == {"report.json"}
