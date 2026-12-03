"""The independent squared-norm oracle must preserve exact dyadic values."""

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rms_norm_audit import exact_squared_norm


def test_extreme_norms_and_zero_signs_agree_with_scalar_rationals():
    bits = np.array(
        [0, 0x80000000, 0x00010000, 0x00800000, 0xBF800000, 0x3FC00000, 0x7F7F0000],
        dtype=np.uint32,
    )
    row = bits.view(np.float32)
    assert exact_squared_norm(row) == sum(Fraction(float(x)) ** 2 for x in row)
    assert exact_squared_norm(row[:2]) == 0


@pytest.mark.parametrize(
    "row",
    [
        np.array([np.nan], dtype=np.float32),
        np.array([np.inf], dtype=np.float32),
        np.array([0.1], dtype=np.float32),
        np.array([1.0], dtype=np.float64),
        np.ones((1, 2), dtype=np.float32),
    ],
)
def test_non_bf16_or_nonfinite_inputs_cannot_receive_an_exact_certificate(row):
    with pytest.raises(ValueError):
        exact_squared_norm(row)
