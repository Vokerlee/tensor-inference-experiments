"""Independent exact recoding, exhaustive-window and cost controls."""

import numpy as np
import pytest

from centered_carry_codes import recode


@pytest.mark.parametrize("mode", ("sign", "midrange", "exhaustive"))
@pytest.mark.parametrize("price", (0, 1, 2, 4))
def test_exact_codes_and_work_envelope(mode, price):
    rng = np.random.default_rng(5917)
    q = rng.integers(-255, 256, (19, 256), dtype=np.int32)
    q[0] = 0
    q[1] = np.arange(256)
    q[2] = -np.arange(256)
    q[3, :240] = 10
    q[3, 240:] = 150
    result = recode(q, mode=mode, offset_price=price)
    restored = (
        result.low.astype(np.int32)
        + 256 * result.high.astype(np.int32)
        + result.centers[:, None]
    )
    np.testing.assert_array_equal(restored, q)
    actual = np.count_nonzero(result.high, axis=-1)
    np.testing.assert_array_equal(result.degree, actual)
    assert np.all(actual + price * (result.centers != 0) <= result.original_degree)
    assert result.centers[0] == 0
    if mode == "exhaustive":
        oracle = []
        for row in q:
            oracle.append(
                min(
                    sum(not -128 <= int(v) - center <= 127 for v in row)
                    + price * (center != 0)
                    for center in range(-127, 129)
                )
            )
        np.testing.assert_array_equal(result.score, oracle)
    weights = rng.integers(-128, 128, (256, 17), dtype=np.int8)
    low = result.low.astype(np.int64) @ weights.astype(np.int64)
    high = result.high.astype(np.int64) @ weights.astype(np.int64)
    corrected = low + 256 * high + result.centers[:, None] * weights.sum(0)
    np.testing.assert_array_equal(corrected, q.astype(np.int64) @ weights)


def test_offset_penalty_can_reject_a_smaller_sparse_degree():
    q = np.zeros((1, 256), np.int32)
    q[0, -1] = 255
    free = recode(q, mode="sign", offset_price=0)
    paid = recode(q, mode="sign", offset_price=1)
    assert free.degree[0] == 0 and free.centers[0] == 128
    assert paid.degree[0] == 1 and paid.centers[0] == 0


@pytest.mark.parametrize(
    "bad",
    (
        np.array([[256]], np.int32),
        np.zeros((1, 257), np.int32),
        np.zeros((1, 256), np.int16),
    ),
)
def test_bad_domains(bad):
    with pytest.raises(ValueError):
        recode(bad, mode="sign", offset_price=1)
