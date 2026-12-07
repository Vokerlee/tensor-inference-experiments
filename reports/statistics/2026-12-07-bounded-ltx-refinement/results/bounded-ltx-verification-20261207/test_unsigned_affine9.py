from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from unsigned_affine9 import encode, multiply


def test_coexisting_offset_sparse_and_dense_high_are_exact():
    x = np.zeros((1, 4, 256), np.float32)
    x[0, 0, 0] = 255
    x[0, 0, 1] = -1
    x[0, 1] = np.linspace(-2, 255, 256, dtype=np.float32)
    x[0, 2] = -255
    source = encode(x)
    w = (
        np.random.default_rng(42)
        .integers(-128, 128, (1, 256, 128), dtype=np.int16)
        .astype(np.int8)
    )
    part, integer, work = multiply(source, w)
    expected = (source.codes.astype(np.int64) + source.centers[..., None]) @ w.astype(
        np.int64
    )
    np.testing.assert_array_equal(integer, expected)
    np.testing.assert_array_equal(
        part, expected.astype(np.float32) * source.steps[..., None]
    )
    assert work["matrix_high_vectors"] == 1
    assert work["sparse_correction_vectors"] == 1
    assert work["offset_correction_vectors"] == 3
    assert np.all(source.codes[0, 3] == 0) and source.centers[0, 3] == 0


def test_uniform_negative_range_retires_integer_above_two_to_23_exactly():
    source = encode(np.full((1, 1, 256), -1000, np.float32))
    weights = np.full((1, 256, 128), -128, np.int8)
    _, integer, _ = multiply(source, weights)
    assert np.min(integer) > 2**23
    np.testing.assert_array_equal(integer, integer.astype(np.float32).astype(np.int32))
