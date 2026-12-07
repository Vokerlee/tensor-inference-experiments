from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fp32_integer_retirement import merge
from endpoint_projection_product import multiply
from test_endpoint_projection_product import source


def test_large_products_cancellation_and_zero_remain_integer_exact():
    base = np.array([[4194304, -4161536, 0], [100, -100, 0], [0, 0, 0]], np.float32)
    high = np.array([[0, 0, 0], [-1, 1, 0], [-0.0, 0.0, 0]], np.float32)
    centers = np.array([-382, 383, 0], np.int16)
    sums = np.array([-32768, 32768, 0], np.float32)
    actual = merge(base, high, centers, sums)
    expected = (
        base.astype(np.int64)
        + 256 * high.astype(np.int64)
        + centers[:, None].astype(np.int64) * sums.astype(np.int64)[None]
    )
    np.testing.assert_array_equal(actual, expected)
    assert actual.max() > 2**23
    assert actual[0, 0] == 510 * 128 * 256
    assert not np.signbit(actual[actual == 0]).any()


def test_signed_receiver_fp32_path_preserves_every_returned_word_and_count():
    selected = source()
    weights = (
        np.random.default_rng(42)
        .integers(-128, 128, (1, 256, 128), dtype=np.int16)
        .astype(np.int8)
    )
    a = multiply(selected, weights)
    b = multiply(selected, weights, retirement="fp32")
    for x, y in zip(a[:2], b[:2], strict=True):
        np.testing.assert_array_equal(x.view(np.uint8), y.view(np.uint8))
    assert a[2] == b[2]


@pytest.mark.parametrize(
    "bad", [np.float32(2**22 + 1), np.float32(0.5), np.float32(np.nan)]
)
def test_invalid_low_port_is_rejected(bad):
    base = np.array([[bad]], np.float32)
    with pytest.raises(ValueError):
        merge(base, np.zeros_like(base), np.zeros(1, np.int16), np.zeros(1, np.float32))


def test_noncanonical_zero_is_an_explicit_port_contract():
    base = np.array([[-0.0]], np.float32)
    with pytest.raises(ValueError, match="canonical"):
        merge(base, np.zeros_like(base), np.zeros(1, np.int16), np.zeros(1, np.float32))


def test_combination_outside_full_query_bound_is_rejected():
    with pytest.raises(ValueError, match="full-query"):
        merge(
            np.array([[2**22]], np.float32),
            np.array([[1024]], np.float32),
            np.array([383], np.int16),
            np.array([32768], np.float32),
        )
