"""Actual integer convolution, overflow fallback, offsets and channel padding."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_affine_winograd import (
    exact_outputs,
    recode,
    transform_source,
    transform_weights,
)


def direct(source, weight):
    result = np.zeros((len(source), len(weight), 2, 2), np.int64)
    for y in range(2):
        for x in range(2):
            result[..., y, x] = np.einsum(
                "mkij,nkij->mn",
                source[:, :, y : y + 3, x : x + 3].astype(np.int64),
                weight.astype(np.int64),
            )
    return result


@pytest.mark.parametrize("mode", ["none", "dc", "planes"])
@pytest.mark.parametrize("weight_mode", ["none", "planes"])
def test_same_codes_produce_exact_integer_outputs(mode, weight_mode):
    rng = np.random.default_rng(20261205)
    source = rng.integers(-12, 13, (3, 37, 4, 4), dtype=np.int8)
    weight = rng.integers(-7, 8, (9, 37, 3, 3), dtype=np.int8)
    result, _ = exact_outputs(source, weight, source_mode=mode, weight_mode=weight_mode)
    np.testing.assert_array_equal(result, direct(source, weight))


def test_both_nonzero_offsets_have_both_corrections_and_no_requantization():
    source = np.full((2, 31, 4, 4), 110, np.int8)
    source[1, 0, 1, 1] = 111
    weight = np.full((3, 31, 3, 3), 70, np.int8)
    result, parts = exact_outputs(source, weight)
    assert np.any(parts["source_correction"] != 0)
    assert np.any(parts["weight_correction"] != 0)
    np.testing.assert_array_equal(result, direct(source, weight))
    with pytest.raises(ValueError, match="fallback"):
        exact_outputs(source, weight, source_mode="none")


def test_dc_only_keeps_all_other_planes_and_original_numerator():
    source = np.full((2, 31, 4, 4), 110, np.int8)
    weight = np.ones((3, 31, 3, 3), np.int8)
    values = transform_source(source)
    shifted = recode(values, axis=2, mode="dc")
    assert np.count_nonzero(shifted.offsets) == 2
    np.testing.assert_array_equal(
        shifted.centered[np.arange(16) != 5], values[np.arange(16) != 5]
    )
    result, _ = exact_outputs(source, weight, source_mode="dc", weight_mode="none")
    np.testing.assert_array_equal(result, direct(source, weight))


def test_large_span_cannot_be_repaired_by_affine_translation():
    values = np.zeros((16, 2, 2), np.int32)
    values[0] = [[-128, 127], [0, 254]]
    shifted = recode(values, axis=2)
    np.testing.assert_array_equal(shifted.eligible, [False, True])
    assert shifted.centered[0, 0].max() == 128


def test_full_256_reduction_needs_integer_identity_not_a_float_bit_claim():
    source = np.full((1, 256, 4, 4), 127, np.int8)
    weight = np.full((1, 256, 3, 3), 127, np.int8)
    result, _ = exact_outputs(source, weight)
    np.testing.assert_array_equal(result, direct(source, weight))
    assert result.max() > 2**24


@pytest.mark.parametrize(
    "bad", [np.zeros((1, 2, 4, 4), np.int16), np.full((1, 2, 4, 4), -128, np.int8)]
)
def test_unsupported_source_contract_rejected(bad):
    with pytest.raises(ValueError):
        transform_source(bad)


def test_weight_transform_bound_is_not_silently_truncated():
    weights = np.full((1, 256, 3, 3), 127, np.int8)
    transformed = transform_weights(weights)
    assert transformed.max() == 9 * 127
    assert not recode(transformed, axis=1, mode="none").eligible.any()
