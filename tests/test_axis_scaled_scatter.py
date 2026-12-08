from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from axis_scaled_scatter import AxisScaledScatter, DOT_LIMIT
from winograd_online_scatter import OnlineColumnScatter


@pytest.mark.parametrize("on", [False, True])
def test_native_fp32_vertical_matches_integer_matrix_inverse_and_scale_count(on):
    rng = np.random.default_rng(814)
    products = rng.integers(-100000, 100000, (4, 4, 3, 7), np.int32)
    alpha = (
        np.broadcast_to(
            np.array([0.01, 0.02, 0.03, 0.04], np.float32)[None, :, None], (4, 4, 3)
        )
        .reshape(16, 3)
        .copy()
    )
    beta = np.full((16, 7), np.float32(0.0031415927))
    stream = AxisScaledScatter(groups=1, windows=3, outputs=7)
    stream.begin_group(
        0, alpha, beta, np.full((4, 3), on), np.ones((16, 3), bool), np.ones(16, bool)
    )
    early = OnlineColumnScatter(groups=1, windows=3, outputs=7)
    expected = np.empty((3, 7, 2, 2), np.float32)
    matrix = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.int64)
    for j in range(4):
        vertical = np.einsum(
            "ai,imn->amn", matrix, products[:, j].astype(np.int64)
        ).astype(np.float32)
        vertical = vertical * alpha[j][None, :, None] * beta[j][None, None, :]
        for y in range(2):
            if j < 3:
                if j == 0:
                    expected[:, :, y, 0] = vertical[y]
                else:
                    expected[:, :, y, 0] += vertical[y]
            if j > 0:
                if j == 1:
                    expected[:, :, y, 1] = vertical[y]
                else:
                    expected[:, :, y, 1] -= vertical[y]
        for i in range(4):
            for m in range(3):
                value = products[i, j, m].astype(np.float32)
                stream.push(0, j, i, m, value)
                early.push(0, j, i, m, value * alpha[i * 4 + j, m] * beta[i * 4 + j])
    reference = expected if on else early.finish()
    np.testing.assert_array_equal(
        stream.finish().view(np.uint32), reference.view(np.uint32)
    )
    assert stream.report()["output_scale_vectors"] == (8 if on else 16) * 3


def test_shared_weight_and_source_steps_are_both_required():
    r = AxisScaledScatter(groups=1, windows=1, outputs=1)
    steps = np.ones((16, 1), np.float32)
    bad = steps.copy()
    bad[4] = 2
    with pytest.raises(ValueError):
        r.begin_group(
            0,
            steps,
            bad,
            np.ones((4, 1), bool),
            np.ones((16, 1), bool),
            np.ones(16, bool),
        )
    with pytest.raises(ValueError):
        r.begin_group(
            0,
            bad,
            steps,
            np.ones((4, 1), bool),
            np.ones((16, 1), bool),
            np.ones(16, bool),
        )


def test_worst_native_int8_vertical_prefix_is_exact_fp32():
    assert 3 * DOT_LIMIT < 2**24
    for signs in ([1, 1, 1, 0], [0, 1, -1, -1]):
        x = np.array(signs, np.int64) * DOT_LIMIT
        a = (np.float32(x[0]) + np.float32(x[1])) + np.float32(x[2])
        b = (np.float32(x[1]) - np.float32(x[2])) - np.float32(x[3])
        assert int(a) == int(x[0] + x[1] + x[2])
        assert int(b) == int(x[1] - x[2] - x[3])
