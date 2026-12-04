"""Feasibility, bounded scores and candidate validity against scalar integers."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_joint_modes import allocate, row_costs


@pytest.mark.parametrize("penalty", (0, 1536))
@pytest.mark.parametrize("tolerance", (1, 4, 6, 16))
def test_random_integer_modes_are_feasible_and_price_boundaries_are_true_minima(
    penalty, tolerance
):
    rng = np.random.default_rng(42)
    errors = np.sort(rng.integers(0, 100000, (9, 16, 4), dtype=np.uint64), axis=2)[
        :, :, ::-1
    ].copy()
    errors[:, :, 3] = 0
    norms = errors[:, :, 0].sum(1) // 2
    result = allocate(
        errors, norms, channels=768, tolerance_bits=tolerance, row_penalty_bytes=penalty
    )
    for t in range(len(errors)):
        modes = [0 if b == 0 else {4: 1, 6: 2, 8: 3}[int(b)] for b in result.widths[t]]
        assert modes[0] == 3
        actual = sum(int(errors[t, i, m]) for i, m in enumerate(modes))
        assert actual == int(result.error[t]) <= int(norms[t]) >> tolerance
        for price, selected in [
            (int(result.low_prices[t]), result.low_modes[t]),
            (int(result.high_prices[t]), result.high_modes[t]),
        ]:
            for i in range(16):
                allowed = [j for j in range(4) if result.valid[t, i, j]]

                def key(j):
                    error, cost = int(errors[t, i, j]), int(result.costs[j])
                    return (
                        (
                            (error << price) + cost
                            if price >= 0
                            else error + (cost << (-price))
                        ),
                        -j,
                    )

                assert selected[i] == min(allowed, key=key)
        assert result.evaluations[t] <= 8


@pytest.mark.parametrize("protected", (False, True))
def test_zero_packet_ties_keep_only_protected_ll_and_avoid_extra_price_passes(
    protected,
):
    result = allocate(
        np.zeros((1, 16, 4), np.uint64),
        np.zeros(1, np.uint64),
        channels=768,
        protect_first=protected,
    )
    np.testing.assert_array_equal(result.widths, [[8 if protected else 0] + [0] * 15])
    assert result.evaluations.item() == 1 and result.error.item() == 0
    assert result.inventory()["source_mode_score_comparisons"] == 48


def test_invalid_coarse_values_cannot_be_chosen_and_unsafe_domains_reject():
    errors = np.broadcast_to(np.array([100, 0, 0, 0], np.uint64), (1, 16, 4)).copy()
    valid = np.ones(errors.shape, bool)
    valid[:, :, 1:3] = False
    result = allocate(errors, np.array([1000], np.uint64), channels=384, valid=valid)
    assert set(result.widths.ravel()) <= {0, 8}
    with pytest.raises(ValueError, match="score range"):
        allocate(
            np.full((1, 16, 4), 2**47, np.uint64) * np.array([1, 1, 1, 0], np.uint64),
            np.zeros(1, np.uint64),
            channels=768,
        )
    with pytest.raises(ValueError, match="fit16"):
        row_costs(768, 65535)
    valid[:, :, 3] = False
    with pytest.raises(ValueError, match="fine8"):
        allocate(errors, np.zeros(1, np.uint64), channels=384, valid=valid)
