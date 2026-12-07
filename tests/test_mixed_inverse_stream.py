from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mixed_inverse_stream import MixedInverseStream


@pytest.mark.parametrize("groups,windows,outputs", [(1, 1, 1), (3, 5, 7), (2, 2, 128)])
def test_mixed_boundary_matches_independent_vertical_matrix_and_float_graph(
    groups, windows, outputs
):
    rng = np.random.default_rng(outputs)
    receiver = MixedInverseStream(groups=groups, windows=windows, outputs=outputs)
    expected = np.empty((windows, outputs, 2, 2), np.float32)
    matrix = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.int64)
    for k in range(groups):
        products = rng.integers(-100000, 100000, (windows, outputs, 4, 4), np.int32)
        powers = rng.integers(-20, 6, windows, np.int16)
        steps = rng.uniform(0.001, 0.1, outputs).astype(np.float32)
        receiver.begin_group(k, powers, steps)
        vertical = (matrix @ products.astype(np.int64)).astype(np.float32)
        vertical = (
            np.ldexp(vertical, powers[:, None, None, None]) * steps[None, :, None, None]
        )
        for j in range(4):
            # Independent explicit horizontal association, not the shared helper.
            for row in range(2):
                value = vertical[:, :, row, j]
                if j < 3:
                    if k == j == 0:
                        expected[:, :, row, 0] = value
                    else:
                        expected[:, :, row, 0] += value
                if j > 0:
                    if k == 0 and j == 1:
                        expected[:, :, row, 1] = value
                    elif j == 1:
                        expected[:, :, row, 1] += value
                    else:
                        expected[:, :, row, 1] -= value
            for i in range(4):
                for m in range(windows):
                    receiver.push(k, j, i, m, products[m, :, i, j])
    np.testing.assert_array_equal(
        receiver.finish().view(np.uint32), expected.view(np.uint32)
    )
    assert receiver.integer_additions == 16 * groups * windows * outputs
    assert receiver.fp32_additions == (12 * groups - 4) * windows * outputs
    assert receiver.converted_values == 8 * groups * windows * outputs
    assert receiver.state["integer_partial_bytes"] == 2 * windows * outputs * 4
    assert receiver.state["fp32_ordered_sum_bytes"] == 4 * windows * outputs * 4


def test_order_alias_overflow_and_incomplete_groups_fail():
    r = MixedInverseStream(groups=1, windows=1, outputs=1)
    with pytest.raises(ValueError):
        r.finish()
    r.begin_group(0, np.zeros(1, np.int16), np.ones(1, np.float32))
    with pytest.raises(ValueError):
        r.push(0, 0, 1, 0, np.zeros(1, np.int32))
    with pytest.raises(ValueError):
        r.push(0, 0, 0, 0, r.vertical[0, 0])
    r.push(0, 0, 0, 0, np.array([2**31 - 1], np.int32))
    with pytest.raises(OverflowError):
        r.push(0, 0, 1, 0, np.ones(1, np.int32))


def test_common_real_scale_does_not_make_horizontal_early_scaling_bit_exact():
    r = MixedInverseStream(groups=1, windows=1, outputs=1)
    r.begin_group(0, np.zeros(1, np.int16), np.array([0.0031415927], np.float32))
    values = np.zeros((4, 4), np.int32)
    values[0, :3] = [1000001, -1000000, 1]
    for j in range(4):
        for i in range(4):
            r.push(0, j, i, 0, values[i : i + 1, j])
    exact = np.float32(2) * np.float32(0.0031415927)
    assert r.finish()[0, 0, 0, 0].view(np.uint32) != exact.view(np.uint32)
