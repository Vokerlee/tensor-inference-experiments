from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nested_binary_precision import prepare
from opportunistic_precision import select_refinement


@pytest.mark.parametrize("scale", [-125, -10, 0, 120])
def test_current_range_and_shared_queries_match_independent_direct_rounding(scale):
    rng = np.random.default_rng(349)
    source = np.ldexp(rng.uniform(-254, 254, (2, 17, 256)).astype(np.float32), scale)
    source[0, 0] = 0
    source[0, 1, :4] = np.ldexp(np.array([-254, 254, 0.5, 1], np.float32), scale)
    result = prepare(source)
    maximum = np.max(np.abs(source.astype(np.float64)), axis=-1)
    assert np.all(result.fine.steps.astype(np.float64) * 254 >= maximum)
    could_halve = (maximum > 0) & (result.exponents > -125)
    assert np.all(
        (result.fine.steps.astype(np.float64) * 127)[could_halve] < maximum[could_halve]
    )
    for encoding in (result.coarse, result.fine):
        expected = np.rint(
            source.astype(np.float64) / encoding.steps[..., None]
        ).astype(np.int32)
        np.testing.assert_array_equal(encoding.codes, expected)
    assert result.statistics["fp32_bit_decoded_values"] == source.size
    assert result.statistics["proposed_packed_carrier_bytes"] == 352 * 34
    for threshold in (4, 8):
        chosen = select_refinement(result.coarse, result.fine, threshold=threshold)
        expected = np.where(
            chosen.precision[..., None] == 9, result.fine.codes, result.coarse.codes
        )
        np.testing.assert_array_equal(chosen.codes, expected)


def test_subnormals_short_reductions_and_overflow_contract():
    source = np.zeros((1, 2, 37), np.float32)
    source[0, 1, 0] = np.finfo(np.float32).smallest_subnormal
    result = prepare(source)
    assert result.exponents[0, 1] == -125
    assert not result.fine.codes.any() and not result.coarse.codes.any()
    assert result.statistics["proposed_packed_carrier_bytes"] == 2 * 51
    with pytest.raises(ValueError):
        prepare(np.full((1, 1, 256), np.finfo(np.float32).max, np.float32))
    for invalid in (np.nan, np.inf):
        with pytest.raises(ValueError):
            prepare(np.full((1, 1, 256), invalid, np.float32))
