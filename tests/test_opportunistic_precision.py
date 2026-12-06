from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from opportunistic_precision import select_refinement
from winograd_precision_control import Encoding, encode
from one_sided_post_precision import split256


def example():
    values = np.full((1, 3, 256), 0.1, np.float32)
    values[0, 0, 9] = 10
    values[0, 1] = np.linspace(-10, 10, 256, dtype=np.float32)
    values[0, 2] = 0
    return encode(values, 8), encode(values, 9)


def test_refine_sparse_row_retain_dense_baseline_and_zero_row():
    coarse, fine = example()
    r = select_refinement(coarse, fine, threshold=1)
    assert r.precision.tolist() == [[9, 8, 8]]
    np.testing.assert_array_equal(r.codes[0, 0], fine.codes[0, 0])
    np.testing.assert_array_equal(r.codes[0, 1:], coarse.codes[0, 1:])
    assert r.steps[0, 0] == fine.steps[0, 0] and r.steps[0, 1] == coarse.steps[0, 1]
    assert r.statistics["sparse_high_entries"] == 1
    assert r.statistics["proposed_lazy_fallback_encoding_values"] == 512


@pytest.mark.parametrize("threshold", [0, 1, 2, 4, 8])
def test_no_adaptive_row_needs_a_dense_high_array_vector(threshold):
    coarse, fine = example()
    r = select_refinement(coarse, fine, threshold=threshold)
    low, high = split256(r.codes)
    assert np.all(np.count_nonzero(high, axis=-1) <= threshold)
    assert np.abs(high.astype(np.int32)).max() <= 1
    np.testing.assert_array_equal(
        low.astype(np.int32) + 256 * high.astype(np.int32), r.codes
    )
    np.testing.assert_array_equal(
        np.any(low != 0, axis=-1), np.any(coarse.codes != 0, axis=-1)
    )


def test_reject_incompatible_occupancy_wide_codes_or_scale():
    coarse, fine = example()
    for bad in (
        Encoding(fine.codes + 256, fine.steps),
        Encoding(fine.codes, fine.steps * 0),
        Encoding(np.ones_like(fine.codes), fine.steps),
    ):
        with pytest.raises(ValueError):
            select_refinement(coarse, bad, threshold=1)
