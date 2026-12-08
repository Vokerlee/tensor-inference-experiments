from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inverse_role_plan import COUNTS, plan


@pytest.mark.parametrize("mode", range(3))
@pytest.mark.parametrize("outlier", range(4))
def test_all_masks_reconstruct_wide_coordinate_roles_without_more_returns(
    mode, outlier
):
    rng = np.random.default_rng(73 + outlier)
    products = rng.integers(-4129024, 4129025, (4, 9), dtype=np.int64)
    for mask in range(16):
        values = products.copy()
        values[[i for i in range(4) if not mask & (1 << i)]] = 0
        expected = (
            {f"p{i}": values[i] for i in range(4)}
            if mode == 0
            else dict(
                a=values[0] + values[1] + values[2], b=values[1] - values[2] - values[3]
            )
        )
        if mode == 2:
            expected["isolated"] = values[outlier]
            if outlier in (0, 1, 2):
                expected["a"] -= values[outlier]
            if outlier in (1, 2, 3):
                expected["b"] -= (1 if outlier == 1 else -1) * values[outlier]
        actual = {name: np.zeros(9, np.int64) for name in expected}
        packets = plan(mode, outlier, mask)
        for packet in packets:
            value = sum(sign * values[i] for i, sign in packet.terms)
            assert np.abs(value).max(initial=0) < 2**24
            for role, sign in packet.routes:
                actual[role] += sign * value
        for role in expected:
            np.testing.assert_array_equal(actual[role], expected[role])
        assert len(packets) == COUNTS[mode, outlier, mask] <= mask.bit_count()
        count = mask.bit_count()
        isolated = int(bool(mask & (1 << outlier)))
        closed_form = (
            count
            if mode == 0
            else min(count, 2)
            if mode == 1
            else isolated + min(count - isolated, 2)
        )
        assert len(packets) == closed_form


def test_single_middle_coordinate_is_one_signed_fanout_not_two_returns():
    packets = plan(2, 1, 4)
    assert len(packets) == 1
    assert packets[0].terms == ((2, 1),)
    assert packets[0].routes == (("a", 1), ("b", -1))
    assert len(plan(2, 1, 15)) == 3
    assert len(plan(1, 0, 15)) == 2
    assert COUNTS.size == 192 and not COUNTS.flags.writeable


@pytest.mark.parametrize("args", [(3, 0, 0), (1, 4, 15), (1, 0, 16), (True, 1, 0)])
def test_invalid_role_contracts_reject(args):
    with pytest.raises(ValueError):
        plan(*args)
