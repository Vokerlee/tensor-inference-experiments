from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpu_int8_matrix import prepare_weights
from integer_microscale_source import CEIL_POLICY, CUTS, DECODE, LEVELS, POLICY, encode
from lowbit_extension_torch import linear


def test_all_multipliers_codes_midpoints_and_adjacent_values_round_directly():
    for e in (-5, 0, 6):
        for m in range(1, 11):
            for index, cut in enumerate(CUTS):
                threshold = np.float32(m * cut * 2.0**e)
                before = np.nextafter(threshold, np.float32(-np.inf))
                after = np.nextafter(threshold, np.float32(np.inf))
                x = np.zeros((1, 256), np.float32)
                x[0, :6] = [before, threshold, after, -before, -threshold, -after]
                x[0, 31] = 12 * m * 2.0**e
                x[0, -1] = 120 * 2.0**e
                result = encode(x, outputs=128, policy=POLICY)
                assert result.exponents.item() == e
                even = index if index % 2 == 0 else index + 1
                expected = m * LEVELS[[index, even, index + 1]]
                np.testing.assert_array_equal(
                    result.codes[0, 0, :6], np.concatenate((expected, -expected))
                )
    assert DECODE.shape == (10, 16) and DECODE.nbytes == 160
    assert DECODE.min() == -120 and DECODE.max() == 120


def test_base_is_the_smallest_containing_binary_scale_including_boundary():
    for amax in [
        60.0,
        120.0,
        121.0,
        240.0,
        1.875,
        np.nextafter(np.float32(1.875), np.float32(np.inf)),
    ]:
        x = np.full((1, 256), amax, np.float32)
        result = encode(x, outputs=128, policy=POLICY)
        beta = 2.0 ** result.exponents.item()
        assert float(x.max()) <= 120 * beta
        assert float(x.max()) > 60 * beta


def test_nearest_microfactor_avoids_the_containing_scales_extreme_overshoot():
    x = np.full((1, 256), 121, np.float32)
    nearest = encode(x, outputs=128, policy=POLICY)
    containing = encode(x, outputs=128, policy=CEIL_POLICY)
    np.testing.assert_array_equal(
        np.ldexp(nearest.codes.astype(np.float32), nearest.exponents[..., None]), 120
    )
    np.testing.assert_array_equal(
        np.ldexp(containing.codes.astype(np.float32), containing.exponents[..., None]),
        144,
    )
    assert nearest.counts["diagnostic_microgroups_with_clipped_extrema"] == 8
    assert containing.counts["diagnostic_microgroups_with_clipped_extrema"] == 0


def test_tail_padding_and_zero_groups_do_not_inflate_valid_factor_histograms():
    x = np.ones((2, 390), np.float32)
    x[0] = 0
    result = encode(x, outputs=5, policy=POLICY)
    assert not result.codes[:, 1, 134:].any()
    assert not result.codes[0].any()
    assert result.counts["valid_microgroups"] == 26
    assert sum(result.counts[f"microfactor_{m}_groups"] for m in range(1, 11)) == 26
    assert result.counts["source_threshold_comparisons"] == 3 * x.size


def test_actual_receiver_matches_independent_int64_dot_at_one_product_per_group():
    torch.set_num_threads(2)
    rng = np.random.default_rng(59)
    x = rng.normal(size=(3, 390)).astype(np.float32)
    q = rng.integers(-127, 128, (5, 2, 256), dtype=np.int16).astype(np.int8)
    q[:, 1, 134:] = 0
    ws = rng.uniform(0.002, 0.02, (5, 2)).astype(np.float32)
    weights = prepare_weights(q, ws)
    output, counts = linear(torch.from_numpy(x), weights, None, POLICY, encoder=encode)
    source = encode(x, outputs=5, policy=POLICY)
    expected = np.zeros((3, 5), np.float32)
    for g in range(2):
        dot = source.codes[:, g].astype(np.int64) @ q[:, g].astype(np.int64).T
        expected += np.ldexp(
            dot.astype(np.float32) * ws[:, g], source.exponents[:, g, None]
        )
    np.testing.assert_array_equal(output.numpy(), expected)
    assert counts["integer_group_products"] == 6


def test_unsupported_numeric_domain_rejects_without_an_implicit_unpriced_fallback():
    with pytest.raises(ValueError):
        encode(
            np.full((1, 256), np.finfo(np.float32).tiny, np.float32),
            outputs=128,
            policy=POLICY,
        )


def test_every_threshold_is_exact_normal_bf16_across_the_admitted_base_domain():
    powers = np.ldexp(np.ones(246, np.float32), np.arange(-125, 121))
    thresholds = (
        powers[:, None, None]
        * np.arange(1, 11, dtype=np.float32)[None, :, None]
        * CUTS.astype(np.float32)[None, None, :]
    )
    assert np.isfinite(thresholds).all()
    assert thresholds.min() >= np.finfo(np.float32).tiny
    assert not np.any(thresholds.view(np.uint32) & np.uint32(65535))


def test_microfactor_midpoint_ties_use_the_nearest_even_integer_factor():
    for m in range(1, 10):
        x = np.zeros((1, 256), np.float32)
        x[0, :32] = 12 * m + 6
        x[0, -1] = 120
        result = encode(x, outputs=128, policy=POLICY)
        chosen = m if m % 2 == 0 else m + 1
        expected = {value: 0 for value in range(1, 11)}
        expected[1] += 6
        expected[10] += 1
        expected[chosen] += 1
        assert {
            value: result.counts[f"microfactor_{value}_groups"] for value in expected
        } == expected
