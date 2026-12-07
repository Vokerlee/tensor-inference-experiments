from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_ltx_error_factors import weight_reference_panel


def test_native_source_fixed_weight_reference_matches_dense_decoded_grid():
    rng = np.random.default_rng(20261207)
    source = rng.normal(size=(4, 512)).astype(np.float32)
    weight = rng.normal(size=(128, 512)).astype(np.float32)
    weight[:, :256] *= np.float32(0.01)
    weight[0] = 0
    bias = rng.normal(size=128).astype(np.float32)
    decoded = np.empty(weight.shape, np.float64)
    for first in (0, 256):
        native = weight[:, first : first + 256]
        # Independent reference, including containing-step roundoff.
        maximum = np.abs(native).max(-1).astype(np.float64)
        exact = np.where(maximum > 0, maximum / 127, 1)
        scale = exact.astype(np.float32)
        scale = np.where(
            scale.astype(np.float64) < exact,
            np.nextafter(scale, np.float32(np.inf)),
            scale,
        )
        codes = np.rint(native / scale[:, None])
        decoded[:, first : first + 256] = (
            codes.astype(np.float64) * scale.astype(np.float64)[:, None]
        )
    actual = weight_reference_panel(source, weight, bias)
    expected = source.astype(np.float64) @ decoded.T + bias.astype(np.float64)[None]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(actual[:, 0], np.repeat(bias[0], 4))


def test_incomplete_group_is_rejected():
    with pytest.raises(ValueError):
        weight_reference_panel(np.ones((4, 255)), np.ones((128, 255)), np.zeros(128))
