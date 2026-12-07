from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from shared_normalization_source import from_scales, prepare
from winograd_precision_control import encode as divided


def direct_queries(source, scales):
    reciprocal = np.nextafter(np.float32(1) / scales, np.float32(0))
    coarse = np.rint(
        np.multiply(source, reciprocal[..., None], dtype=np.float32)
    ).astype(np.int32)
    fine = np.rint(
        np.multiply(source, np.ldexp(reciprocal, 1)[..., None], dtype=np.float32)
    ).astype(np.int32)
    return coarse, fine


@pytest.mark.parametrize("exponent", [-125, -80, 0, 80, 119])
@pytest.mark.parametrize("factor", [1, 1.0009765625, 1.234567, 3.1415927])
def test_all_relevant_midpoints_and_fp32_neighbors_match_two_direct_products(
    exponent, factor
):
    scale = np.float32(factor * 2.0**exponent)
    cuts = np.arange(-126.75, 127, 0.25, dtype=np.float64)
    values = (cuts * float(scale)).astype(np.float32)
    source = np.stack(
        (
            np.nextafter(values, np.float32(-np.inf)),
            values,
            np.nextafter(values, np.float32(np.inf)),
        ),
        axis=-1,
    )[None]
    scales = np.full(source.shape[:-1], scale, np.float32)
    result = from_scales(source, scales)
    expected = direct_queries(source, scales)
    np.testing.assert_array_equal(result.coarse.codes, expected[0])
    np.testing.assert_array_equal(result.fine.codes, expected[1])


@pytest.mark.parametrize("exponent", [-125, 0, 119])
def test_all_finite_bf16_patterns_in_the_containing_domain(exponent):
    scale = np.float32(2.0**exponent)
    values = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
    values = values[np.isfinite(values)]
    values = values[np.abs(values.astype(np.float64)) <= 127 * float(scale)]
    source = values[None, :, None]
    result = from_scales(source, np.full(source.shape[:-1], scale, np.float32))
    coarse, fine = direct_queries(source, result.coarse.steps)
    np.testing.assert_array_equal(result.coarse.codes, coarse)
    np.testing.assert_array_equal(result.fine.codes, fine)


def test_preparation_does_one_per_value_fp32_product_and_no_per_value_division(
    monkeypatch,
):
    source = np.random.default_rng(42).normal(size=(2, 19, 256)).astype(np.float32)
    products, divisions = [], []
    multiply, divide = np.multiply, np.divide

    def product(lhs, rhs, **kwargs):
        if np.shape(lhs) == source.shape:
            products.append(np.shape(lhs))
        return multiply(lhs, rhs, **kwargs)

    def division(lhs, rhs, **kwargs):
        divisions.append(np.shape(rhs))
        return divide(lhs, rhs, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(np, "multiply", product)
        context.setattr(np, "divide", division)
        result = prepare(source)
    assert products == [source.shape] and divisions == [source.shape[:-1]]
    np.testing.assert_array_equal(result.coarse.steps, divided(source, 8).steps)
    coarse, fine = direct_queries(source, result.coarse.steps)
    np.testing.assert_array_equal(result.coarse.codes, coarse)
    np.testing.assert_array_equal(result.fine.codes, fine)
    assert result.statistics["fp32_normalization_products"] == source.size
    assert result.statistics["integer_query_values"] == 2 * source.size


def test_zeros_tails_maximum_values_and_explicit_reciprocal_domain():
    source = np.zeros((1, 2, 37), np.float32)
    source[0, 1, 0] = np.finfo(np.float32).max
    result = prepare(source)
    assert not result.coarse.codes[0, 0].any() and not result.fine.codes[0, 0].any()
    assert result.coarse.codes[0, 1, 0] == 127 and result.fine.codes[0, 1, 0] == 254
    assert result.statistics["proposed_packed_carrier_bytes"] == 102
    with pytest.raises(ValueError):
        prepare(
            np.full((1, 1, 256), np.finfo(np.float32).smallest_subnormal, np.float32)
        )
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError):
            prepare(np.full((1, 1, 256), bad, np.float32))
    with pytest.raises(ValueError, match="containing"):
        from_scales(np.ones((1, 1, 1), np.float32), np.full((1, 1), 0.001, np.float32))


def test_rounding_the_fine_integer_is_not_the_shared_coarse_query():
    value = np.nextafter(
        np.nextafter(np.float32(0.5), np.float32(np.inf)), np.float32(np.inf)
    )
    result = from_scales(np.array([[[value]]], np.float32), np.ones((1, 1), np.float32))
    assert result.coarse.codes.item() == result.fine.codes.item() == 1
    assert np.rint(result.fine.codes.item() / 2) == 0
