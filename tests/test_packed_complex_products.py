"""Independent wide products, original-grid identity and paid packing boundaries."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_pair_quantization import encode
from packed_complex_products import execute, pack, prepare
from post_control_batch_dots import direct


@pytest.mark.parametrize("channels", [1, 17, 64, 127, 128])
@pytest.mark.parametrize("outputs", [1, 7, 128])
def test_native_two_dots_equal_independent_four_int64_products(channels, outputs):
    rng = np.random.default_rng(channels + outputs)
    ar, ai = [rng.integers(-127, 128, (9, channels), dtype=np.int8) for _ in range(2)]
    wr, wi = [
        rng.integers(-127, 128, (outputs, channels), dtype=np.int8) for _ in range(2)
    ]
    ar[0] = ai[0] = 0
    before = [a.copy() for a in (ar, ai, wr, wi)]
    banks = prepare(wr, wi)
    actual = execute(ar, ai, banks)
    a, b, u, v = [x.astype(np.int64) for x in (ar, ai, wr.T, wi.T)]
    np.testing.assert_array_equal(actual.real, a @ u - b @ v)
    np.testing.assert_array_equal(actual.imag, a @ v + b @ u)
    assert banks.payload_bytes == 4 * channels * outputs
    assert actual.work["packed_source_bytes"] == 2 * 9 * channels
    assert actual.work["source_packing_scalar_assignments"] == 2 * 9 * channels
    assert actual.work["issued_vectors"] == 16
    assert actual.work["valid_macs"] == 16 * 2 * channels * outputs
    assert actual.work["fixed_fp32_return_bytes"] == 16 * 512
    assert not banks.real.flags.writeable and not banks.imag.flags.writeable
    for original, after in zip(before, (ar, ai, wr, wi), strict=True):
        np.testing.assert_array_equal(original, after)


@pytest.mark.parametrize("sign", [-1, 1])
def test_components_match_original_three_product_grid_bitwise_after_scaling(sign):
    rng = np.random.default_rng(128)
    source = (
        rng.standard_normal((17, 128)) + 1j * rng.standard_normal((17, 128))
    ).astype(np.complex64)
    weight = (
        rng.standard_normal((7, 128)) + 1j * rng.standard_normal((7, 128))
    ).astype(np.complex64)
    a, b = [encode(x, "sum-aware", sign=sign) for x in (source, weight)]
    actual = execute(*a.codes[:2], prepare(*b.codes[:2]))
    dots = [direct(x, y.T)[0] for x, y in zip(a.codes, b.codes, strict=True)]
    expected = (
        dots[0] - dots[1],
        dots[2] - dots[0] - dots[1] if sign == 1 else dots[0] + dots[1] - dots[2],
    )
    for native, old in zip((actual.real, actual.imag), expected, strict=True):
        np.testing.assert_array_equal(native, old)
        new_float = native.astype(np.float32) * a.steps[:, None]
        new_float *= b.steps[None]
        old_float = old.astype(np.float32) * a.steps[:, None]
        old_float *= b.steps[None]
        np.testing.assert_array_equal(
            new_float.view(np.uint32), old_float.view(np.uint32)
        )


def test_shared_packed_source_and_complete_zero_weight_work():
    ar = np.ones((3, 128), np.int8)
    ai = -ar
    packed = pack(ar, ai)
    assert packed.shape == (3, 256) and packed.nbytes == 768
    result = execute(
        ar, ai, prepare(np.zeros((7, 128), np.int8), np.zeros((7, 128), np.int8))
    )
    assert (
        result.work["issued_vectors"] == 0
        and result.work["software_integer_matmul_calls"] == 0
    )
    assert result.work["packed_source_bytes"] == 768
    assert not result.real.any() and not result.imag.any()


@pytest.mark.parametrize("channels", [0, 129, 256])
def test_input_overflow_and_illegal_geometry_are_rejected(channels):
    x = np.zeros((1, channels), np.int8)
    with pytest.raises(ValueError):
        prepare(x, x)
    with pytest.raises(ValueError):
        pack(x, x)


def test_int8_minimum_must_not_wrap_during_prepared_negation():
    x = np.full((1, 128), -128, np.int8)
    z = np.zeros_like(x)
    with pytest.raises(ValueError):
        prepare(z, x)
    with pytest.raises(ValueError):
        pack(x, z)
