from pathlib import Path
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_carry_pattern_cache import replay
from carry_pattern_cache import simulate


def test_degree_two_pattern_bypasses_result_cache_without_losing_work():
    p = ((0, 1), (255, -2))
    result = simulate(
        [p] * 4,
        cohort=4,
        lines=8,
        kind="result",
        replacement="lru",
        result_bits=16,
        minimum_result_degree=3,
        maximum_coefficient=2,
    )
    assert result["lookups"] == result["local_value_write_bytes"] == 0
    assert result["remaining_vector_steps"] == 8
    assert result["rhs_read_bytes"] == 8 * 128


def test_three_hits_are_needed_to_pay_one_degree_three_fill():
    p = ((0, 1), (1, -1), (255, 2))
    costs = []
    for repetitions in (3, 4):
        r = simulate(
            [p] * repetitions,
            cohort=4,
            lines=1,
            kind="result",
            replacement="lru",
            result_bits=16,
            minimum_result_degree=3,
            maximum_coefficient=2,
        )
        costs.append(
            r["rhs_read_bytes"]
            + r["local_value_write_bytes"]
            + r["local_value_read_bytes"]
            - repetitions * 3 * 128
        )
    assert costs == [0, -128]


def test_int16_correction_range_is_exact_even_at_degree_eight_magnitude_two():
    weights = np.array([-128, 127] * 128, np.int8)
    for coefficient in (-2, 2):
        full = np.int64(coefficient) * weights[:8].astype(np.int64).sum()
        assert np.int64(np.int16(full)) == full
    worst = np.full((8, 128), -128, np.int8)
    correction = (np.full(8, 2, np.int64)[:, None] * worst).sum(axis=0)
    assert np.abs(correction).max() == 2048
    np.testing.assert_array_equal(
        correction.astype(np.int16).astype(np.int64), correction
    )


def test_signed_coefficients_context_flush_and_timestamp_oracle():
    rng = random.Random(442)
    universe = [
        None,
        ((0, 1),),
        ((1, -2), (9, 1)),
        ((0, 1), (9, -1), (255, 2)),
        ((0, 1), (9, -1), (255, -2)),
    ]
    for _ in range(50):
        stream = [rng.choice(universe) for _ in range(31)]
        for bits in (16, 32):
            for minimum in (1, 3):
                config = dict(
                    cohort=4,
                    lines=2,
                    kind="result",
                    replacement="lru",
                    result_bits=bits,
                    minimum_result_degree=minimum,
                    maximum_coefficient=2,
                )
                assert simulate(stream, **config) == replay(
                    stream, dict(threshold=8, **config)
                )


def test_nonresult_cache_rejects_result_only_options():
    with pytest.raises(ValueError):
        simulate(
            [], cohort=4, lines=8, kind="weight-row", replacement="lru", result_bits=16
        )


def test_fractional_coefficient_is_not_an_integer_carry():
    with pytest.raises(ValueError):
        simulate(
            [((0, 1.5),)],
            cohort=4,
            lines=1,
            kind="result",
            replacement="lru",
            maximum_coefficient=2,
        )
