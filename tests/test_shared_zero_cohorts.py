"""Independent mask counts and cases where zeros cannot remove K256 issues."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from shared_zero_cohorts import census, quantize


def test_five_and_seven_bit_controls_match_independent_containment_and_rne():
    source = np.random.default_rng(42).normal(size=(9, 768)).astype(np.float32)
    source[0] = 0
    for bits in (5, 7):
        codes, exponents = quantize(source, bits)
        grouped = source.astype(np.float64).reshape(9, 3, 256)
        limit = (1 << (bits - 1)) - 1
        amax = np.abs(grouped).max(-1)
        steps = np.exp2(np.ceil(np.log2(np.maximum(amax, 1e-100) / limit)))
        steps[amax == 0] = 1
        scaled = grouped / steps[..., None]
        lower = np.floor(scaled)
        fraction = scaled - lower
        independent = lower + (
            (fraction > 0.5) | ((fraction == 0.5) & (lower % 2 == 1))
        )
        np.testing.assert_array_equal(codes.reshape(grouped.shape), independent)
        np.testing.assert_array_equal(np.exp2(exponents), steps)
        assert np.max(np.abs(codes.astype(np.int16))) <= limit
        for exponent in (-10, 0, 10):
            boundary = np.full((1, 256), np.ldexp(float(limit), exponent), np.float32)
            _, actual = quantize(boundary, bits)
            assert actual.item() == exponent


def test_independent_union_counts_with_short_final_cohort():
    rng = np.random.default_rng(42)
    codes = rng.integers(-1, 2, (11, 12), dtype=np.int8)
    result = census(codes, np.zeros((11, 3), np.int16), 4, reduction=4)
    expected = 0
    for row in result["cohorts"]:
        active = {
            index
            for vector in codes[row["start"] : row["start"] + row["rows"]]
            for index, value in enumerate(vector)
            if value != 0
        }
        expected += row["rows"] * (12 - len(active))
        assert sum(row["active_k_by_group"]) == len(active)
    assert result["cohorts"][-1]["rows"] == 3
    assert result["common_zero_fraction"] == expected / codes.size


def test_dense_union_and_scale_barrier_defeat_scalar_sparsity():
    codes = np.zeros((4, 512), np.int8)
    codes[:, 0] = codes[:, 256] = 1
    different = census(codes, np.array([[0, 1]] * 4, np.int16), 4)
    assert different["scalar_zero_fraction"] > 0.99
    assert different["totals"]["within_group_row_blocks"] == 8
    assert different["totals"]["scale_compatible_row_blocks"] == 8
    assert different["totals"]["optimistic_row_blocks"] == 4
    same = census(codes, np.zeros((4, 2), np.int16), 4)
    assert same["totals"]["scale_compatible_row_blocks"] == 4
    rotating = np.eye(256, dtype=np.int8)
    assert (
        census(rotating, np.zeros((256, 1), np.int16), 256)["common_zero_fraction"] == 0
    )


def test_exact_binary_boundary_even_rounding_and_zero_group():
    source = np.zeros((2, 256))
    source[0, :7] = [7, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5]
    codes, exponents = quantize(source, 4)
    np.testing.assert_array_equal(codes[0, :7], [7, 0, 2, 2, 0, -2, -2])
    assert not exponents.any()
    source[0, 0] = np.nextafter(7.0, np.inf)
    _, exponents = quantize(source, 4)
    assert exponents[0, 0] == 1


def test_unified_scale_removes_barrier_with_an_explicit_accuracy_cost():
    source = np.zeros((4, 768))
    source[:, :256] = 1
    source[:, 256:512] = 2
    source[:, 512:] = 64
    grouped, _ = quantize(source, 4)
    unified, exponent = quantize(source, 4, reduction=768)
    assert np.count_nonzero(grouped) == source.size
    assert not unified[:, :512].any()
    total = np.repeat(exponent, 3, axis=1)
    schedule = census(unified, total, 4)
    assert schedule["totals"]["scale_compatible_row_blocks"] == 4
    weights = np.arange(768 * 3).reshape(768, 3) % 255 - 127
    full = unified.astype(np.int64) @ weights
    packed = unified[:, 512:].astype(np.int64) @ weights[512:]
    np.testing.assert_array_equal(full, packed)
    # Exactness is relative to the unified quantized operator. The original
    # small values were actually discarded; this is not lossless inference.
    assert np.sum(np.square(np.ldexp(unified, total[:, :1]) - source)) > 0
