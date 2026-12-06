from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lowbit_extension import encode as direct_encode
from microscale_source import encode, fold, fp4
from lowbit_extension_torch import linear
from cpu_int8_matrix import prepare_weights


def test_engine_codebook_midpoint_ties_are_even_at_an_explicit_containing_scale():
    # Maximum6 fixes scale1; all remaining values are exact FP4 midpoints.
    x = np.array([[6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]], np.float32)
    q, e, _ = fp4(x, 8)
    np.testing.assert_array_equal(q, [[12, 0, 2, 2, 4, 4, 8, 8]])
    np.testing.assert_array_equal(e, [-1])


def test_common_source_folding_preserves_every_represented_element():
    rng = np.random.default_rng(59)
    q = rng.choice(np.array([-12, -8, -3, 0, 1, 6, 12], np.int8), size=(3, 2, 8, 32))
    e = rng.integers(-9, -5, size=(3, 2, 8), dtype=np.int16)
    aligned, anchor, fits, _ = fold(q, e)
    assert fits.all()
    original = np.ldexp(q.astype(np.float64), e[..., None]).reshape(3, 2, 256)
    recovered = np.ldexp(aligned.astype(np.float64), anchor[..., None])
    np.testing.assert_array_equal(original, recovered)


def test_guard_prices_positive_128_and_negative_128_differently_ignoring_zeros():
    q = np.zeros((2, 1, 8, 32), np.int8)
    q[:, 0, 0, 0] = 1
    q[0, 0, 1, 0], q[1, 0, 1, 0] = 8, -8
    e = np.full((2, 1, 8), -100, np.int16)
    e[:, 0, :2] = [0, 4]
    aligned, _, fits, _ = fold(q, e)
    np.testing.assert_array_equal(fits[:, 0], [False, True])
    assert aligned[1, 0, 32] == -128


def test_rejected_row_uses_exact_direct8_from_original_source_and_keeps_tail():
    x = np.ones((1, 390), np.float32)
    x[:, 32:64] *= 1024
    result = encode(x, outputs=384, policy="f4g32-fallback8")
    baseline = direct_encode(x, outputs=384, policy="uniform8")
    assert result.counts["fallback8_groups"] == 1
    np.testing.assert_array_equal(result.codes[:, 0], baseline.codes[:, 0])
    np.testing.assert_array_equal(result.exponents[:, 0], baseline.exponents[:, 0])
    assert not result.codes[:, 1, 134:].any()
    assert result.counts["coarse_encoder_values"] == 256


@pytest.mark.parametrize("policy", ["f4g256", "f4g32-fallback8"])
def test_actual_integer_receiver_has_one_product_per_k_group_and_finite_reference(
    policy,
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(18)
    x = rng.normal(size=(3, 390)).astype(np.float32)
    w = rng.integers(-127, 128, size=(5, 2, 256), dtype=np.int16).astype(np.int8)
    w[:, 1, 134:] = 0
    weights = prepare_weights(w, np.ones((5, 2), np.float32))
    actual, counts = linear(torch.from_numpy(x), weights, None, policy, encoder=encode)
    encoded = encode(x, outputs=5, policy=policy)
    expected = np.zeros((3, 5), np.float32)
    for g in range(2):
        dot = encoded.codes[:, g].astype(np.int64) @ w[:, g].astype(np.int64).T
        expected += np.ldexp(dot.astype(np.float32), encoded.exponents[:, g, None])
    np.testing.assert_array_equal(actual.numpy(), expected)
    assert counts["integer_group_products"] == 6


def test_zero_sources_are_exact_and_unsupported_reconstruction_domain_is_explicit():
    result = encode(
        np.zeros((2, 256), np.float32), outputs=128, policy="f4g32-fallback8"
    )
    assert not result.codes.any() and not result.counts["fallback8_groups"]
    with pytest.raises(ValueError):
        fp4(np.full((1, 32), np.finfo(np.float32).tiny, np.float32), 32)
