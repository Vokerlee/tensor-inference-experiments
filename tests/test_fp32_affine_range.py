from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fp32_affine_range import containing, encode


@pytest.mark.parametrize("bits", (8, 9))
def test_all_finite_bf16_patterns_extrema_use_containing_scales_and_bounded_reciprocals(
    bits,
):
    patterns = np.arange(65536, dtype=np.uint32) << 16
    values = patterns.view(np.float32)
    magnitudes = np.abs(values[np.isfinite(values)])
    lower, upper = -magnitudes, np.roll(magnitudes, 97)
    result = containing(lower, upper, bits)
    supported = result.supported
    assert supported.any() and (~supported).any()
    exact = (upper.astype(np.float64) - lower.astype(np.float64)) / ((1 << bits) - 1)
    assert np.all(result.steps[supported].astype(np.float64) >= exact[supported])
    assert np.all(
        result.steps[supported].astype(np.float64)
        * result.reciprocals[supported].astype(np.float64)
        <= 1
    )
    assert np.all(result.steps[supported] >= np.finfo(np.float32).tiny)


@pytest.mark.parametrize("bits", (8, 9))
def test_extreme_opposite_fp32_endpoints_do_not_require_a_finite_span(bits):
    values = np.zeros((1, 8, 256), np.float32)
    values[:, :, 0] = np.finfo(np.float32).max
    values[:, :, 1] = -np.finfo(np.float32).max
    source, work = encode(values, bits=bits)
    assert np.isfinite(source.steps).all()
    assert np.isfinite(source.reconstructed()).all()
    assert work["per_value_divisions"] == work["runtime_fp64_operations"] == 0
    assert work["rounded_fp32_reciprocals"] == 8


@pytest.mark.parametrize("bits", (8, 9))
def test_zero_rows_are_exact_and_tiny_scale_requires_declared_fallback(bits):
    values = np.zeros((1, 8, 256), np.float32)
    source, _ = encode(values, bits=bits)
    np.testing.assert_array_equal(source.reconstructed(), 0)
    np.testing.assert_array_equal(source.steps, 1)
    values[:, :, 0] = np.finfo(np.float32).smallest_subnormal
    with pytest.raises(ValueError, match="fallback"):
        encode(values, bits=bits)
    with pytest.raises(ValueError, match="zero-containing"):
        containing(np.ones(8, np.float32), np.ones(8, np.float32), bits)


@pytest.mark.parametrize("bits", (8, 9))
def test_random_fp32_endpoint_mantissas_bound_scale_inflation(bits):
    rng = np.random.default_rng(6251)
    lower = -rng.integers(0, 0x7F800000, 65536, dtype=np.uint32).view(np.float32)
    upper = rng.integers(0, 0x7F800000, 65536, dtype=np.uint32).view(np.float32)
    result = containing(lower, upper, bits)
    supported = result.supported
    exact = (upper.astype(np.float64) - lower.astype(np.float64)) / ((1 << bits) - 1)
    current = result.steps[supported].astype(np.float64)
    assert np.all(current >= exact[supported])
    assert np.all(current <= exact[supported] * (1 + 16 * np.finfo(np.float32).eps))
    assert np.all(current * result.reciprocals[supported].astype(np.float64) <= 1)
