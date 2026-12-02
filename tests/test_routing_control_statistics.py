"""Exhaustive assignment checks for conditional controls, without inference."""

import itertools
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from routing_control_statistics import matched_choices


def test_exact_moments_and_best_choice_match_all_small_assignments():
    rng = np.random.default_rng(7460)
    for n in range(1, 11):
        baseline, candidate = rng.random((2, n))
        for k in range(n + 1):
            selected = np.arange(n) < k
            summary, draws, _ = matched_choices(
                baseline, candidate, selected, [0, n], trials=64, seed=1
            )
            delta = candidate - baseline
            exact = np.array(
                [
                    baseline.sum() + delta[list(ids)].sum()
                    for ids in itertools.combinations(range(n), k)
                ]
            )
            assert np.isclose(summary["matched_expected_sse"], exact.mean(), atol=1e-14)
            assert np.isclose(summary["matched_sse_variance"], exact.var(), atol=1e-14)
            assert np.isclose(summary["best_same_count_sse"], exact.min(), atol=1e-14)
            assert draws.min() >= exact.min() - 1e-13
            assert draws.max() <= exact.max() + 1e-13


def test_seeded_controls_preserve_each_stratum_count_and_keep_zero_count_fixed():
    baseline, candidate = np.zeros(7), np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
    selected = np.array([True, False, True, False, False, True, True])
    args = baseline, candidate, selected, [0, 4, 5, 7]
    a, draws, rows = matched_choices(*args, trials=256, seed=123)
    b, repeated, _ = matched_choices(*args, trials=256, seed=123)
    assert a == b and np.array_equal(draws, repeated)
    assert [r["selected"] for r in rows] == [2, 0, 2]
    possible = {sum(ids) + 96 for ids in itertools.combinations([1, 2, 4, 8], 2)}
    assert set(draws) == possible
    assert a["monte_carlo_at_least_as_good_count"] == int(
        (draws <= a["actual_sse"]).sum()
    )


@pytest.mark.parametrize(
    "bad", ["shape", "mask", "negative", "nan", "offsets", "empty", "trials", "seed"]
)
def test_rejects_misaligned_or_undefined_controls(bad):
    baseline, candidate = np.ones(3), np.ones(3)
    selected, offsets, trials, seed = np.zeros(3, dtype=bool), [0, 3], 8, 1
    if bad == "shape":
        candidate = candidate[:2]
    elif bad == "mask":
        selected = selected.astype(np.int8)
    elif bad == "negative":
        candidate[0] = -1
    elif bad == "nan":
        baseline[0] = np.nan
    elif bad == "offsets":
        offsets = [0, 1, 1, 3]
    elif bad == "empty":
        offsets = [0, 2]
    elif bad == "trials":
        trials = 0
    elif bad == "seed":
        seed = -1
    with pytest.raises(ValueError):
        matched_choices(
            baseline, candidate, selected, offsets, trials=trials, seed=seed
        )
