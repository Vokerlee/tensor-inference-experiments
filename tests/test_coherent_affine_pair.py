"""RNE parity, bounded correction intermediates and independent wide products."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_affine_pair import encode, quantize, restore
from coherent_pair_quantization import encode as symmetric
from post_control_batch_dots import direct


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("method", ["joint", "zero", "midpoint", "mean"])
def test_planned_admission_is_coherent_at_disparate_exponents_and_ties(sign, method):
    rng = np.random.default_rng(2172)
    for exponent in (-126, -100, -10, 0, 50, 100):
        x = (
            rng.standard_normal((7, 256), dtype=np.float32)
            + 1j * rng.standard_normal((7, 256), dtype=np.float32)
        ).astype(np.complex64) * np.float32(2.0**exponent)
        x[0] = 0
        result = encode(x, method=method, sign=sign)
        qr, qi, total = [value.astype(np.int32) for value in result.codes]
        np.testing.assert_array_equal(total, qr + sign * qi)
        assert all(abs(q).max(initial=0) <= 127 for q in (qr, qi, total))
        assert np.all(np.isfinite(result.steps)) and np.all(
            result.steps >= np.finfo(np.float32).tiny
        )
        assert result.work["scalar_candidate_checks_max"] <= 8


def test_raw_rounding_then_integer_translation_has_an_explicit_tie_policy():
    x = np.asarray([[0.5 + 0.5j, 1.5 + 1.5j]], np.complex64)
    steps = np.ones(1, np.float32)
    centers = np.ones((1, 2), np.int8)
    result = quantize(x, steps, centers, -1)
    np.testing.assert_array_equal(result[0], [[-1, 1]])
    # Centering the floating value before RNE would instead produce zeros.
    assert np.all(np.rint(x.real - centers[:, 0, None]) == 0)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("channels,outputs", [(1, 1), (255, 7), (256, 128)])
def test_three_native_dots_plus_offsets_match_independent_int64_complex_product(
    sign, channels, outputs
):
    rng = np.random.default_rng(2173)
    source = (
        rng.standard_normal((4, channels), dtype=np.float32)
        + 1j * rng.standard_normal((4, channels), dtype=np.float32)
        + np.complex64(2 - 3j)
    ).astype(np.complex64)
    weight = (
        rng.standard_normal((outputs, channels), dtype=np.float32)
        + 1j * rng.standard_normal((outputs, channels), dtype=np.float32)
    ).astype(np.complex64)
    a = encode(source, sign=sign)
    b = symmetric(weight, "sum-aware", sign=sign)
    dots = [direct(x, y.T)[0] for x, y in zip(a.codes, b.codes, strict=True)]
    dr = dots[0] - dots[1]
    di = dots[2] - dots[0] - dots[1] if sign == 1 else dots[0] + dots[1] - dots[2]
    sums = np.stack([q.astype(np.int32).sum(axis=-1) for q in b.codes[:2]]).astype(
        np.int16
    )
    rr, ii, work = restore(dr, di, a.centers, sums)
    ar = a.codes[0].astype(np.int64) + a.centers[:, 0, None]
    ai = a.codes[1].astype(np.int64) + a.centers[:, 1, None]
    br, bi = [q.astype(np.int64).T for q in b.codes[:2]]
    np.testing.assert_array_equal(rr.astype(np.int64), ar @ br - ai @ bi)
    np.testing.assert_array_equal(ii.astype(np.int64), ar @ bi + ai @ br)
    assert work["correction_vector_multiplies"] == 2 * np.count_nonzero(a.centers)
    assert work["prepared_weight_sum_payload_bytes"] == 4 * outputs


def test_maximum_prefix_and_correction_values_stay_below_two_to_24():
    prefix = 2 * 256 * 127**2
    r = np.asarray([[prefix]], np.int32)
    i = r.copy()
    centers = np.asarray([[127, 127]], np.int8)
    sums = np.asarray([[32512], [-32512]], np.int16)
    rr, ii, _ = restore(r, i, centers, sums)
    assert int(rr[0, 0]) == 16516096 and np.max(abs(rr)) < 2**24
    assert np.max(abs(ii)) < 2**24
    with pytest.raises(ValueError):
        restore(np.asarray([[prefix + 1]], np.int32), i, centers, sums)


def test_unbounded_input_or_centers_never_silently_clip():
    with pytest.raises(ValueError):
        quantize(
            np.full((1, 1), 1000 + 0j, np.complex64),
            np.ones(1, np.float32),
            np.zeros((1, 2), np.int8),
            -1,
        )
    with pytest.raises(ValueError):
        quantize(
            np.zeros((1, 1), np.complex64),
            np.ones(1, np.float32),
            np.asarray([[-128, 0]], np.int8),
            -1,
        )
