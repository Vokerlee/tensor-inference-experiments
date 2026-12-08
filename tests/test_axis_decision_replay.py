import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from axis_decision_replay import DecisionReplay
from axis_batch_receiver import source_encoding
from inverse_axis_scale_sharing import shared, orient


def reference(tmp_path):
    headers = tmp_path / "headers.jsonl.gz"
    record = dict(
        case="seq",
        layer="conv",
        batch_start=0,
        locations_yx=[[0, 0]],
        groups=[dict(channel_start=0, admitted=np.ones((4, 4), bool).tolist())],
    )
    headers.write_bytes(gzip.compress((json.dumps(record) + "\n").encode(), mtime=0))
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            dict(
                status="complete",
                axis="row",
                headers=headers.name,
                headers_sha256=hashlib.sha256(headers.read_bytes()).hexdigest(),
                cases=[dict(case="seq", status="complete")],
            )
        )
    )
    return report


def test_counterfactual_lookup_requires_exact_geometry_single_visit_and_coverage(
    tmp_path,
):
    replay = DecisionReplay(reference(tmp_path), case="seq", axis="row")
    with pytest.raises(ValueError):
        replay.finish()
    with pytest.raises(ValueError):
        replay.lookup("conv", 0, [(0, 4)])
    assert replay.lookup("conv", 0, [(0, 0)])[0].all()
    assert replay.finish()["verified_batches"] == 1
    with pytest.raises(ValueError):
        replay.lookup("conv", 0, [(0, 0)])


@pytest.mark.parametrize("on", [False, True])
def test_fixed_routing_still_quantizes_current_values_and_steps(on):
    values = np.arange(1, 97, dtype=np.float32).reshape(16, 2, 3)
    forced = np.full((4, 2), on)
    result, flags, stats = source_encoding(
        values, "range2.0", "row", forced_flags=forced
    )
    expected = orient(shared(values, "row" if on else "coordinate"), "row")
    np.testing.assert_array_equal(result.codes, expected.codes)
    np.testing.assert_array_equal(result.steps, expected.steps)
    assert np.array_equal(flags, forced)
    assert stats["counterfactual_mode_changes"] == int(
        np.count_nonzero(forced != stats["natural_admitted"])
    )


def test_header_mutation_and_wrong_axis_are_rejected(tmp_path):
    path = reference(tmp_path)
    with pytest.raises(ValueError):
        DecisionReplay(path, case="seq", axis="column")
    (tmp_path / "headers.jsonl.gz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        DecisionReplay(path, case="seq", axis="row")


@pytest.mark.parametrize("group", range(4))
def test_fixed_group_policy_matches_explicit_grouping_without_range_decisions(group):
    values = np.arange(1, 97, dtype=np.float32).reshape(16, 2, 3)
    flags = np.zeros((4, 2), bool)
    flags[group] = True
    fixed, chosen, stats = source_encoding(values, f"fixed{group}", "row")
    forced, _, _ = source_encoding(values, "range2.0", "row", forced_flags=flags)
    np.testing.assert_array_equal(fixed.codes, forced.codes)
    np.testing.assert_array_equal(fixed.steps, forced.steps)
    assert np.array_equal(chosen, flags)
    assert stats["range_compares"] == stats["counterfactual_mode_changes"] == 0
