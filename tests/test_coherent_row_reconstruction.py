"""Independent INT64 dots, exact flags, actual issued rows and degenerate cases."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_row_reconstruction import equal_rows, imaginary, third_dot
from post_control_batch_dots import direct


@pytest.mark.parametrize("channels,outputs", [(1, 1), (255, 7), (256, 128)])
@pytest.mark.parametrize("zero_weights", [False, True])
def test_elided_products_preserve_wide_complex_dots_and_fixed_return_counts(
    channels, outputs, zero_weights
):
    rng = np.random.default_rng(2162)
    real = rng.integers(-63, 64, (7, channels), dtype=np.int8)
    imag = real.copy()
    imag[1] = -real[1]
    imag[2, 0] = np.int8(1 if real[2, 0] != 1 else 2)
    real[3] = imag[3] = 0
    wr = rng.integers(-63, 64, (channels, outputs), dtype=np.int8)
    wi = rng.integers(-63, 64, (channels, outputs), dtype=np.int8)
    if zero_weights:
        wr[:] = wi[:] = 0
    total = (real.astype(np.int16) + imag).astype(np.int8)
    weights = (wr.astype(np.int16) + wi).astype(np.int8)
    flags = equal_rows(real, imag) & np.any(total != 0, axis=-1)
    assert flags.tolist() == [True, False, False, False, True, True, True]
    p0, _ = direct(real, wr)
    p1, _ = direct(imag, wi)
    old, old_work = direct(total, weights)
    new, work = third_dot(total, weights, flags)
    wide = real.astype(np.int64) @ wi.astype(np.int64) + imag.astype(
        np.int64
    ) @ wr.astype(np.int64)
    np.testing.assert_array_equal(imaginary(p0, p1, new, flags).astype(np.int64), wide)
    np.testing.assert_array_equal(imaginary(p0, p1, new, flags), old - p0 - p1)
    assert (
        work["issued_vectors"] + work["elided_third_vectors"]
        == old_work["issued_vectors"]
    )
    assert work["zero_coordinate_rows"] == old_work["zero_coordinate_rows"]
    assert np.abs(wide).max(initial=0) < 2**24


def test_close_rows_are_not_treated_as_equal():
    a = np.ones((2, 256), np.int8)
    b = a.copy()
    b[1, -1] = 2
    assert equal_rows(a, b).tolist() == [True, False]


def test_all_reconstructed_rows_issue_no_hidden_native_matmul():
    a = np.full((3, 256), 2, np.int8)
    w = np.ones((256, 7), np.int8)
    value, work = third_dot(a, w, np.ones(3, bool))
    assert not np.any(value)
    assert work["software_integer_matmul_calls"] == work["issued_vectors"] == 0
    assert work["elided_third_vectors"] == 3


@pytest.mark.parametrize("flags", [np.ones(3, np.int8), np.ones(4, bool)])
def test_invalid_flags_reject(flags):
    with pytest.raises(ValueError):
        third_dot(np.ones((3, 256), np.int8), np.ones((256, 7), np.int8), flags)
