"""A different moment formula and draw algorithm must reject corrupted evidence."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from routing_control_statistics import matched_choices
from routing_value_audit import audit_common_energy, audit_statistics


@pytest.fixture
def evidence():
    rng = np.random.default_rng(7463)
    baseline, candidate = rng.random((2, 12))
    take = np.array([True, False] * 6)
    offsets = np.array([0, 5, 8, 12])
    summary, draws, strata = matched_choices(
        baseline, candidate, take, offsets, trials=256, seed=8
    )
    return baseline, candidate, take, offsets, {**summary, "strata": strata}, draws


def test_independent_probability_moments_and_sorted_key_replay_match(evidence):
    checked = audit_statistics(*evidence)
    assert checked["actual_sse"] == pytest.approx(evidence[4]["actual_sse"])


@pytest.mark.parametrize("mutation", ["draw", "count", "mean", "variance", "stratum"])
def test_false_conditional_statistics_are_rejected(evidence, mutation):
    changed = deepcopy(evidence)
    saved, draws = changed[4:]
    if mutation == "draw":
        draws[0] += 1
    elif mutation == "count":
        saved["monte_carlo_at_least_as_good_count"] += 1
    elif mutation == "mean":
        saved["matched_expected_sse"] += 1
    elif mutation == "variance":
        saved["matched_sse_variance"] += 1
    else:
        saved["strata"][0]["selected"] += 1
    with pytest.raises(ValueError):
        audit_statistics(*changed)


def test_plane_aggregation_bound_accepts_fp32_and_rejects_bad_coefficients():
    rng = np.random.default_rng(7464)
    plane = rng.random((46, 3), dtype=np.float32)
    inverse = np.arange(1, 47, dtype=np.float64) / 16
    weighted = plane * inverse.astype(np.float32)[:, None]
    saved = weighted.sum(0)
    audit_common_energy(plane, inverse, 3, 1, saved)
    with pytest.raises(ValueError):
        audit_common_energy(plane, inverse, 3, 1, saved + 1)


def test_near_zero_gain_uses_sum_scale_without_hiding_a_real_change():
    rng = np.random.default_rng(7465)
    baseline = rng.random(64) * 1e5
    candidate = rng.random(64) * 1e5
    take = np.ones(64, dtype=bool)
    offsets = np.arange(0, 65, 16)
    summary, draws, strata = matched_choices(
        baseline, candidate, take, offsets, trials=8, seed=1
    )
    saved = {**summary, "strata": strata}
    checked = audit_statistics(baseline, candidate, take, offsets, saved, draws)
    assert checked["gain_roundoff_allowance"] < 1e-5
    saved["sse_advantage_over_matched_expectation"] += 1e-3
    with pytest.raises(ValueError, match="summation allowance"):
        audit_statistics(baseline, candidate, take, offsets, saved, draws)
