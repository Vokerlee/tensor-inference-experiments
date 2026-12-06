from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_microscale_source import CUTS, POLICY, encode as direct_fp4
from lowbit_extension import encode as direct_uniform
from quarter_lattice_source import encode, queries, round_shift


@pytest.mark.parametrize("exponent", [-125, -5, 0, 120])
def test_every_factor_midpoint_and_fp32_neighbor_keeps_all_direct_queries(exponent):
    rows = []
    for factor in range(1, 11):
        for cut in CUTS:
            midpoint = np.float32(factor * cut * 2.0**exponent)
            before = np.nextafter(midpoint, np.float32(-np.inf))
            after = np.nextafter(midpoint, np.float32(np.inf))
            x = np.zeros(256, np.float32)
            x[:6] = [before, midpoint, after, -before, -midpoint, -after]
            x[31] = 12 * factor * 2.0**exponent
            x[-1] = 120 * 2.0**exponent
            rows.append(x)
    values = np.stack(rows)
    e = np.full((len(values),), exponent, np.int16)
    carrier = encode(values, e)
    result = queries(carrier)
    fp4 = direct_fp4(values, outputs=128, policy=POLICY)
    uniform = direct_uniform(values, outputs=128, policy="uniform5")
    np.testing.assert_array_equal(result.fp4, fp4.codes[:, 0])
    np.testing.assert_array_equal(result.pot5, uniform.codes[:, 0])
    expected_r = np.rint(np.ldexp(values.astype(np.float64), -exponent)).astype(
        np.int16
    )
    np.testing.assert_array_equal(result.reference8, expected_r)


@pytest.mark.parametrize("exponent", [-125, 0, 120])
def test_all_finite_bf16_patterns_in_domain_match_independent_rto(exponent):
    values = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
    values = values[np.isfinite(values)]
    valid = np.abs(values.astype(np.float64)) <= 120 * 2.0**exponent
    values = values[valid, None]
    e = np.full((len(values),), exponent, np.int16)
    actual = encode(values, e)
    normalized = np.ldexp(values.astype(np.float64), 2 - exponent)
    magnitude = np.abs(normalized)
    truncated = np.trunc(magnitude).astype(np.int16)
    expected = (truncated | (magnitude != truncated).astype(np.int16)) * np.sign(
        values
    ).astype(np.int16)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        round_shift(actual, 2), np.rint(normalized / 4).astype(np.int16)
    )


def test_existing_one_continuation_bit_does_not_preserve_both_fp4_tie_directions():
    below = np.nextafter(np.float32(15), np.float32(-np.inf))
    above = np.nextafter(np.float32(15), np.float32(np.inf))
    x = np.zeros((2, 256), np.float32)
    x[:, :3] = [below, 15, above]
    x[:, 31] = [36, 120]
    x[:, -1] = 120
    carrier = encode(x, np.zeros(2, np.int16))
    np.testing.assert_array_equal(carrier[:, :3], [[59, 60, 61], [59, 60, 61]])
    result = queries(carrier)
    np.testing.assert_array_equal(result.fp4[:, :3], [[12, 12, 18], [10, 20, 20]])
    # r=15 has dyadic tie-up continuation [0,1,1], which conflates the two
    # cases that the first FP4 query needs to distinguish.
    continuation = x[0, :3] >= 15
    np.testing.assert_array_equal(continuation, [False, True, True])
    np.testing.assert_array_equal(result.reference8[:, :3], 15)


def test_a_half_grid_rto_carrier_loses_a_required_midpoint():
    x = np.array(
        [
            np.nextafter(np.float32(0.5), np.float32(-np.inf)),
            0.5,
            np.nextafter(np.float32(0.5), np.float32(np.inf)),
        ],
        np.float32,
    )
    half = np.trunc(2 * x).astype(np.int16)
    half |= (2 * x != half).astype(np.int16)
    np.testing.assert_array_equal(half, 1)
    np.testing.assert_array_equal(np.rint(x), [0, 0, 1])
    quarter = encode(x[None, :], np.zeros(1, np.int16))
    np.testing.assert_array_equal(quarter, [[1, 2, 3]])
    np.testing.assert_array_equal(round_shift(quarter, 2), [[0, 0, 1]])


def test_tails_zeros_subnormal_bits_and_invalid_domains_are_explicit():
    x = np.zeros((2, 37), np.float32)
    x[1, 0] = np.finfo(np.float32).smallest_subnormal
    carrier = encode(x, np.zeros(2, np.int16))
    assert carrier[1, 0] == 1 and not carrier[0].any()
    result = queries(carrier)
    assert result.fp4.shape == x.shape and not result.fp4.any()
    for invalid in [np.inf, np.nan, 121]:
        with pytest.raises(ValueError):
            encode(np.array([[invalid]], np.float32), np.zeros(1, np.int16))
