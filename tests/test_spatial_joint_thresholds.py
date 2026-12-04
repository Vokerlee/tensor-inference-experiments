"""Threshold argmins against arbitrary-precision scores and exhaustive search."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_joint_thresholds import choose_thresholds, search_price


@pytest.mark.parametrize(
    "costs", ([0, 3, 3, 3], [0, 390, 582, 774], [0, 65533, 65534, 65535])
)
def test_threshold_choices_equal_exact_integer_scores_at_every_price(costs):
    rng = np.random.default_rng(42)
    errors = np.sort(rng.integers(0, 2**47, (49, 16, 4), dtype=np.uint64), axis=2)[
        :, :, ::-1
    ].copy()
    errors[:, :, 3] = 0
    errors[:, 0] = 0
    errors[:, 1, :3] = [3, 2, 1]
    valid = rng.random(errors.shape) > 0.4
    valid[:, :, 3] = True
    prices = np.arange(-32, 17, dtype=np.int16)
    selected, spent = choose_thresholds(
        errors, np.array(costs, np.uint64), prices, valid
    )
    for t, price in enumerate(prices):
        expected = []
        for row in range(16):

            def key(mode):
                d, c, p = int(errors[t, row, mode]), costs[mode], int(price)
                return ((d << p) + c if p >= 0 else d + (c << -p), -mode)

            expected.append(min((m for m in range(4) if valid[t, row, m]), key=key))
        assert selected[t].tolist() == expected
        assert int(spent[t]) == sum(
            int(errors[t, r, m]) for r, m in enumerate(expected)
        )


def test_exact_threshold_ties_prefer_higher_mode_and_reject_overflow():
    errors = np.broadcast_to(np.array([3, 2, 1, 0], np.uint64), (1, 16, 4)).copy()
    costs = np.array([0, 1, 2, 3], np.uint64)
    prices = np.array([0], np.int16)
    valid = np.ones_like(errors, bool)
    modes, _ = choose_thresholds(errors, costs, prices, valid)
    assert np.all(modes == 3)
    errors[:, :, 0] = 2**47
    with pytest.raises(ValueError, match="bounded"):
        choose_thresholds(errors, costs, prices, valid)


def test_every_seed_threshold_pair_returns_first_feasible_and_queries_bound():
    maximum = 0
    for seed in range(-32, 17):
        for truth in range(-32, 17):
            result = search_price(lambda p: p >= truth, seed)
            assert result.high == truth
            assert len(dict(result.queries)) == len(result.queries)
            assert dict(result.queries)[truth]
            if truth > -32:
                assert not dict(result.queries)[truth - 1]
            maximum = max(maximum, len(result.queries))
    assert maximum == 9


def test_hints_validate_domain_and_infeasible_upper_bound():
    with pytest.raises(ValueError, match="seed"):
        search_price(lambda _: True, 17)
    with pytest.raises(ValueError, match="feasible"):
        search_price(lambda _: False, 0)
