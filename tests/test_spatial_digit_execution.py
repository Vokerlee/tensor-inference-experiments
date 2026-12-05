"""Actual INT32 execution, force-direct control, full dot and tile layout."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_digit_execution import (
    assemble_tiles,
    direct_outputs,
    dot_i8,
    evaluate,
    prepare,
)


def oracle(source, weights):
    result = np.empty((len(source), len(weights), 2, 2), np.int64)
    for y in range(2):
        for x in range(2):
            lhs = source[:, :, y : y + 3, x : x + 3].astype(np.int64)
            result[:, :, y, x] = np.einsum(
                "mcuv,ncuv->mn", lhs, weights.astype(np.int64)
            )
    return result


def test_sgemm_dot_matches_full_int64_at_physical_limits():
    rng = np.random.default_rng(413)
    lhs = rng.integers(-127, 128, (17, 256), dtype=np.int16).astype(np.int8)
    rhs = rng.integers(-127, 128, (256, 128), dtype=np.int16).astype(np.int8)
    np.testing.assert_array_equal(
        dot_i8(lhs, rhs), lhs.astype(np.int64) @ rhs.astype(np.int64)
    )


@pytest.mark.parametrize("mode", ["none", "dc", "planes"])
def test_actual_compacted_digit_calls_and_direct_fallback_restore_all_outputs(mode):
    rng = np.random.default_rng(413)
    source = rng.integers(-127, 128, (5, 128, 4, 4), dtype=np.int16).astype(np.int8)
    source[0] = 100
    source[1] = 0
    weights = rng.integers(-31, 32, (11, 128, 3, 3), dtype=np.int8)
    output, cost = evaluate(source, prepare(weights), source_mode=mode)
    np.testing.assert_array_equal(output, oracle(source, weights))
    assert cost["fast_rows"] > 0 and cost["fallback_rows"] > 0
    direct, dc = evaluate(source, prepare(weights), source_mode=mode, force_direct=True)
    np.testing.assert_array_equal(output, direct)
    assert dc["issued_vectors"] == cost["direct_vectors"] and dc["saved_vectors"] == 0


@pytest.mark.parametrize("mode", ["none", "dc", "planes"])
def test_int32_reconstruction_keeps_integers_above_fp32_consecutive_range(mode):
    source = np.full((2, 256, 4, 4), 127, np.int8)
    weights = np.full((3, 256, 3, 3), 127, np.int8)
    result, cost = evaluate(source, prepare(weights), source_mode=mode)
    assert result.dtype == np.int32 and result.max() > 2**24
    np.testing.assert_array_equal(result, oracle(source, weights))
    assert cost["saved_vectors"] > 0


def test_direct_path_packs_live_channels_before_physical_padding():
    source = np.ones((3, 128, 4, 4), np.int8)
    weights = np.ones((5, 128, 3, 3), np.int8)
    result, vectors = direct_outputs(source, weights)
    np.testing.assert_array_equal(result, oracle(source, weights))
    assert vectors == 3 * 20


def test_tile_assembly_does_not_swap_regions_or_spatial_axes():
    values = np.arange(8 * 3 * 2 * 2).reshape(8, 3, 2, 2)
    actual = assemble_tiles(values, 2)
    for r in range(2):
        for t, (y, x) in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))):
            np.testing.assert_array_equal(
                actual[r, :, y : y + 2, x : x + 2], values[4 * r + t]
            )


def test_negative128_is_outside_the_symmetric_operand_contract():
    with pytest.raises(ValueError):
        dot_i8(np.full((1, 256), -128, np.int8), np.ones((256, 1), np.int8))


def test_empty_digit_path_does_not_bypass_the_operand_contract():
    with pytest.raises(ValueError):
        direct_outputs(
            np.zeros((1, 512, 4, 4), np.int8), np.zeros((1, 512, 3, 3), np.int8)
        )
