"""Encoded integer replay and output-index contracts for all3D control paths."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convolution3d_runtime import SCHEMES, encode_source, inverse, multiply, prepare


def operands(channels=3, outputs=5):
    rng = np.random.default_rng(7469)
    return (
        torch.from_numpy(rng.normal(size=(2, channels, 4, 6, 6)).astype(np.float32)),
        torch.from_numpy(
            rng.normal(size=(outputs, channels, 3, 3, 3)).astype(np.float32)
        ),
    )


@pytest.mark.parametrize("kind", SCHEMES)
@pytest.mark.parametrize("channels", [3, 257])
def test_integer_dots_scale_order_and_assembled_output_shapes(kind, channels):
    patches, weight = operands(channels=channels)
    plan = prepare(weight, kind)
    source = encode_source(patches, plan)
    products, work = multiply(source, plan)
    q = source.codes.numpy().astype(np.int64)
    w = plan.weights.codes.numpy().astype(np.int64)
    reference = None
    for group in range(q.shape[2]):
        integer = q[:, :, group] @ w[:, group * 256 : (group + 1) * 256]
        assert np.abs(integer).max() <= 256 * 127**2
        partial = (
            integer.astype(np.float32)
            * source.scales.numpy()[:, :, group, None]
            * plan.weights.scales.numpy()[:, group, None]
        )
        reference = partial if reference is None else reference + partial
    np.testing.assert_array_equal(products.numpy(), reference)
    result = inverse(products, plan, 2)
    assert result.shape == (2, 5, 2, 4, 4) and torch.isfinite(result).all()
    assert work["integer_partial_vectors"] == source.scales.numel()
    assert work["conditional_zero_gated_vectors"] <= work["integer_partial_vectors"]
    assert work["one_n128_k256_rhs_code_bytes"] == 32768
    assert plan.weights.codes.dtype == torch.int8 and source.codes.dtype == torch.int8


def test_spatial_and_temporal_output_coordinates_match_independent_basis():
    patches, weight = operands(channels=1, outputs=1)
    for kind in SCHEMES:
        plan = prepare(weight, kind)
        source = encode_source(patches, plan)
        products = (
            torch.arange(
                len(plan.weights.codes) * source.codes.shape[1], dtype=torch.float32
            ).reshape(len(plan.weights.codes), source.codes.shape[1], 1)
            / 16
        )
        actual = inverse(products, plan, 2)
        if kind == "direct-im2col":
            for region in range(2):
                for t, y, x in np.ndindex(2, 4, 4):
                    assert (
                        actual[region, 0, t, y, x]
                        == products[0, region * 32 + t * 16 + y * 4 + x, 0]
                    )
        else:
            if kind == "spatial-f2":
                axis = plan.output_transform.output.numpy().astype(np.float64)
                coefficients = np.kron(axis, axis)
            else:
                coefficients = plan.output_transform.numpy().astype(np.float64).T
            exact = np.einsum(
                "pmn,op->omn", products.numpy().astype(np.float64), coefficients
            )
            for region in range(2):
                for t, y, x in np.ndindex(2, 4, 4):
                    if kind == "spatial-f2":
                        row = (2 * (y // 2) + x // 2) * 4 + t * 2 + region
                        coordinate = 2 * (y % 2) + x % 2
                    elif kind == "spatial-sfc46":
                        row = t * 2 + region
                        coordinate = 4 * y + x
                    elif kind == "full-3d-f2":
                        row = (2 * (y // 2) + x // 2) * 2 + region
                        coordinate = 4 * t + 2 * (y % 2) + x % 2
                    else:
                        row = region
                        coordinate = t * 16 + y * 4 + x
                    assert actual[region, 0, t, y, x] == exact[coordinate, row, 0]


def test_factorized_inverse_uses_same_products_but_an_explicit_graph():
    patches, weight = operands()
    plan = prepare(weight, "temporal-f2-spatial-sfc46")
    source = encode_source(patches, plan)
    products, _ = multiply(source, plan)
    flat = inverse(products, plan, 2)
    factored = inverse(products, plan, 2, graph="temporal-factorized")
    absolute = torch.einsum(
        "pmn,po->mno", products.double().abs(), plan.output_transform.double().abs()
    ).reshape_as(flat)
    eps = torch.finfo(torch.float32).eps
    gamma = 1024 * eps / (1 - 1024 * eps)
    assert (
        (flat.double() - factored.double()).abs()
        <= 2 * gamma * absolute + torch.finfo(torch.float32).tiny
    ).all()
    direct = prepare(weight, "direct-im2col")
    direct_source = encode_source(patches, direct)
    direct_products, _ = multiply(direct_source, direct)
    with pytest.raises(ValueError):
        inverse(direct_products, direct, 2, graph="temporal-factorized")


def test_preparation_is_reusable_and_malformed_inputs_are_rejected():
    patches, weight = operands()
    plan = prepare(weight, "spatial-f2")
    before = plan.weights.codes.clone()
    source = encode_source(patches, plan)
    multiply(source, plan)
    assert torch.equal(before, plan.weights.codes)
    for bad in (
        patches[:, :, :3],
        patches.double(),
        patches * float("nan"),
        patches.requires_grad_(),
    ):
        with pytest.raises(ValueError):
            encode_source(bad, plan)
    with pytest.raises(ValueError):
        multiply(replace(source, regions=3), plan)
    with pytest.raises(ValueError):
        prepare(weight, "unknown")


def test_zero_flags_are_conditional_and_do_not_erase_dense_reference_work():
    patches, weight = operands()
    plan = prepare(torch.zeros_like(weight), "temporal-f2-spatial-sfc46")
    state = encode_source(torch.zeros_like(patches), plan)
    products, work = multiply(state, plan)
    assert work["conditional_zero_gated_vectors"] == 0
    assert work["integer_partial_vectors"] > 0 and not products.any()
    assert torch.all(state.scales == 1) and not state.codes.any()
