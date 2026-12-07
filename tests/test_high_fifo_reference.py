from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from high_fifo_reference import NO_REFERENCE, multiply
from post_affine_control import AffineEncoding


def source(codes):
    codes = codes[None].astype(np.int32)
    return AffineEncoding(
        codes,
        np.linspace(0.01, 0.1, codes.shape[1], dtype=np.float32)[None],
        None,
        np.full(codes.shape[:-1], -127, np.int16),
        "zero-point9-unsigned",
    )


def test_changed_low_values_and_scales_share_only_high_products_across_zero_rows():
    codes = np.zeros((8, 256), np.int32)
    codes[0, :30] = 300
    codes[1] = codes[0] + 1
    codes[3] = codes[1] + 1
    codes[4:6] = 400
    codes[4:6, :2] = 20
    codes[6] = 400
    codes[7] = codes[4]
    encoded = source(codes)
    weights = np.arange(256 * 8, dtype=np.int16).reshape(256, 8).astype(np.int8)
    replay = multiply(encoded, weights)
    direct = multiply(encoded, weights, reuse=False)
    expected = (
        encoded.codes[0].astype(np.int64) + encoded.centers[0, :, None]
    ) @ weights.astype(np.int64)
    np.testing.assert_array_equal(replay.integer, expected)
    np.testing.assert_array_equal(direct.integer, expected)
    assert replay.plan.references.tolist() == [
        0,
        0,
        NO_REFERENCE,
        0,
        4,
        4,
        NO_REFERENCE,
        4,
    ]
    assert replay.work["high_seed_products"] == 2
    assert replay.work["exact_reference_rows"] == 4
    assert replay.work["additional_snapshot_copies"] == 0
    assert replay.work["decision_matrix_products"] == 0
    assert not replay.seed_products[0].flags.writeable


def test_all_direct_thresholds_preserve_dense_signed_integer_oracle():
    rng = np.random.default_rng(873)
    codes = rng.integers(0, 512, (32, 256), dtype=np.int32)
    codes[1::2] = codes[::2]
    codes[1::2] ^= 1
    encoded = source(codes)
    weights = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
    expected = (codes.astype(np.int64) + encoded.centers[0, :, None]) @ weights.astype(
        np.int64
    )
    for limit in (0, 1, 2, 4):
        replay = multiply(encoded, weights, degree_limit=limit)
        np.testing.assert_array_equal(replay.integer, expected)
        assert replay.work["exact_reference_rows"] == 16


def test_extreme_signed_weights_preserve_full_integer_results():
    codes = np.full((2, 256), 511, np.int32)
    codes[0, :5] = 100
    encoded = source(codes)
    weights = np.full((256, 128), -128, np.int8)
    replay = multiply(encoded, weights)
    expected = (codes.astype(np.int64) - 127) @ weights.astype(np.int64)
    np.testing.assert_array_equal(replay.integer, expected)
    with pytest.raises(ValueError, match="matching signed"):
        multiply(encoded, weights.astype(np.int16))
