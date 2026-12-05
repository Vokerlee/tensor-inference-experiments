from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from regional_int8_quantization import encode_rows
from regional_wide_source import (
    direct_oracle,
    encode_source,
    evaluate,
    source_digit_statistics,
)


def test_eight_bit_encoding_preserves_original_codes_steps_and_subnormal_clamp():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 3, 6, 6)).astype(np.float32)
    x[0] = 0
    x[1] *= np.nextafter(np.float32(0), np.float32(1))
    old, new = encode_rows(x, "linear"), encode_source(x, 8)
    np.testing.assert_array_equal(old.codes, new.codes)
    np.testing.assert_array_equal(old.steps, new.steps)
    assert new.codes.dtype == np.int32
    assert old.minimum_step_clamped_groups == new.minimum_step_clamped_groups


@pytest.mark.parametrize("bits", [8, 9, 10, 11])
def test_actual_wide_direct_oracle_and_source_statistics(bits):
    limit = 2 ** (bits - 1) - 1
    rng = np.random.default_rng(bits)
    source = rng.integers(-limit, limit + 1, (4, 256, 4, 4), dtype=np.int32)
    weights = rng.integers(-127, 128, (3, 256, 3, 3), dtype=np.int8)
    actual = direct_oracle(source, weights, bits)
    for y in range(2):
        for x in range(2):
            expected = np.einsum(
                "mcij,ncij->mn",
                source[:, :, y : y + 3, x : x + 3].astype(np.int64),
                weights.astype(np.int64),
            )
            np.testing.assert_array_equal(actual[:, :, y, x], expected)
    stats = source_digit_statistics(source, bits)
    assert stats["values"] == 16 * 4 * 256
    assert stats["stage_bounds"]["signed_int32_stage_bound_sufficient"]


@pytest.mark.parametrize("bits", [9, 10, 11])
def test_wide_encoder_nearest_even_extrema_and_zero(bits):
    limit = 2 ** (bits - 1) - 1
    row = np.array(
        [[-limit, -1.5, -0.5, 0.5, 1.5, limit], [0, 0, 0, 0, 0, 0]], np.float32
    )
    result = encode_source(row, bits)
    np.testing.assert_array_equal(result.codes[0], [-limit, -2, 0, 0, 2, limit])
    np.testing.assert_array_equal(result.steps, [1, 1])


def test_zero_operator_retirement_and_presence_skip_all_products():
    source = np.zeros((2, 257, 6, 6), np.float32)
    weight = np.ones((129, 257, 3, 3), np.float32)
    bias = np.arange(129, dtype=np.float32)
    result, groups = evaluate(source, weight, bias, 11)
    np.testing.assert_array_equal(
        result, np.broadcast_to(bias[None, :, None, None], (2, 129, 4, 4))
    )
    assert len(groups) == 2
    assert all(not np.any(g["forced_f2_presence_digit_pair_vectors"]) for g in groups)


@pytest.mark.parametrize("bits", [7, 12, True])
def test_old_or_unproved_precision_is_not_silently_admitted(bits):
    with pytest.raises(ValueError):
        encode_source(np.ones((1, 2), np.float32), bits)
