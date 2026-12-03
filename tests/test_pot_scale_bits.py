"""Exhaustive BF16 maxima and exact rational containment/minimality checks."""

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pot_scale_bits import contained


def test_all_finite_positive_bf16_maxima_have_minimal_supported_pot_steps():
    values = (np.arange(0x7F80, dtype=np.uint32) << 16).view(np.float32)
    result = contained(values)
    assert result.valid[0] and not result.active[0] and result.step[0] == 1
    for i in np.flatnonzero(result.valid & result.active):
        value = Fraction(float(values[i]))
        step = Fraction(float(result.step[i]))
        assert 127 * step >= value
        assert 127 * step / 2 < value
    # Unsupported nonzero steps lie below the declared normal FP32 scale range.
    unsupported = (~result.valid) & result.active
    assert np.all(
        values[unsupported].astype(np.float64) / 127 < np.finfo(np.float32).tiny
    )


def test_threshold_and_next_fp32_neighbor_select_different_scales():
    boundary = np.float32(127 / 64)
    values = np.array([boundary, np.nextafter(boundary, np.float32(np.inf))])
    result = contained(values)
    assert result.valid.all()
    assert result.step.tolist() == [2**-6, 2**-5]


def test_proxy_requires_its_own_normal_domain_and_preserves_zero_groups():
    result = contained(np.array([0, 1, 2**100, np.nan, -1], dtype=np.float32))
    proxy, valid = result.proxy()
    assert valid.tolist() == [True, True, False, False, False]
    assert proxy[0] == 0 and proxy[1] == 2**-14
