"""Independent direct arithmetic and semantic-domain controls."""

import itertools
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from single_mix_filter import evaluate, filter_menu


@pytest.mark.parametrize("sign", (-1, 1))
def test_direct_fp32_identity_at_all_one_bit_source_scale_patterns(sign):
    rng = np.random.default_rng(20261210)
    weights = rng.integers(-63, 64, (3, 256, 17), dtype=np.int16)
    weight_steps = rng.integers(-20, 21, 17, dtype=np.int32)
    for pattern in itertools.product((0, 1), repeat=4):
        steps = np.broadcast_to(np.array(pattern, np.int32)[:, None], (4, 3)).copy()
        codes = rng.integers(-127, 128, (4, 3, 256), dtype=np.int16)
        eb, ec = pattern[1:3]
        if eb >= ec:
            codes[1] = rng.integers(-60, 61, codes[1].shape)
            codes[2] = -sign * (codes[1] << (eb - ec)) + rng.integers(-2, 3, codes[2].shape)
        else:
            codes[2] = rng.integers(-60, 61, codes[2].shape)
            codes[1] = -sign * (codes[2] << (ec - eb)) + rng.integers(-2, 3, codes[1].shape)
        actual = evaluate(codes, steps, weights, weight_steps, sign=sign)
        terms = [
            [
                np.ldexp(
                    codes[out + tap].astype(np.float32) @ weights[tap].astype(np.float32),
                    steps[out + tap, :, None] + weight_steps,
                )
                for tap in range(3)
            ]
            for out in range(2)
        ]
        expected = np.stack([(p[0] + p[1]) + p[2] for p in terms])
        assert np.array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_inactive_metadata_does_not_change_the_middle_physical_value():
    codes = np.zeros((4, 1, 128), np.int16)
    codes[2] = 31
    steps = np.array([[0], [0], [20], [0]], np.int32)
    weights = np.full((3, 128, 1), 3, np.int16)
    result = evaluate(codes, steps, weights, np.zeros(1, np.int32))
    expected = np.ldexp(np.float32(31 * 3 * 128), 20)
    assert np.array_equal(result, np.full((2, 1, 1), expected, np.float32))


def test_real_algebra_is_not_a_wide_scale_fp32_identity():
    codes = np.array([-125, 29, 26, 11], np.float32)
    values = np.ldexp(codes, np.array([14, -7, 0, 4]))
    u, v, w = np.array([52, -50, -17], np.float32)
    direct = (values[0] * u + values[1] * v) + values[2] * w
    rewrite = (values[0] * u + (values[1] - values[2]) * v) + values[2] * (w + v)
    assert direct.view(np.uint32) != rewrite.view(np.uint32)


def test_overwide_codes_and_scales_require_rejection():
    codes = np.zeros((4, 1, 1, 128), np.int16)
    steps = np.zeros((4, 1, 1), np.int32)
    codes[0, 0, 0, 0] = 128
    with pytest.raises(ValueError):
        filter_menu(codes, steps)
    codes.fill(1)
    steps[0] = 2
    result = filter_menu(codes, steps)
    assert not result["single_mix_eligibility"]["-1"].any()
