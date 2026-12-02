"""Streaming inverse correctness, receiving work and bounded explicit state."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import streamed_bilinear_receiver as streamed
from paired_bilinear_runtime import encode_source, prepare as prepare_family
from paired_shared_weights import candidates, prepare as prepare_shared
from shared_encoded_products import multiply as dense
from zero_product_rows import elide_zero_rows


def fixture(mask, *, fallback=False, device="cpu"):
    g = torch.Generator().manual_seed(7420)
    weight = torch.randn(129, 257, 3, 3, generator=g).to(device)
    patches = torch.randn(len(mask), 257, 6, 6, generator=g).to(device)
    patches[1] = 0
    families = {
        name: prepare_family(weight, family=name, observer_format=None)
        for name in ("f2", "sfc46")
    }
    if fallback:
        families["f2"].weights.codes[0, 0, 0] = 127
        families["sfc46"].weights.codes[candidates()[0][0], 0, 0] = -127
    families, shared = prepare_shared(families)
    selected = torch.tensor(mask, device=device)
    arguments = []
    for name in ("f2", "sfc46"):
        state = encode_source(patches, families[name], observe=False)
        rows = (selected if name == "sfc46" else ~selected).repeat(state.subtiles)
        arguments.extend(
            (state.codes[:, rows].contiguous(), state.scales[:, rows].contiguous())
        )
    return arguments, shared, streamed.prepare(families, shared)


def exact_inverse(products, inverse):
    matrix = torch.zeros(
        len(inverse.terms), inverse.tile**2, dtype=torch.float64, device=products.device
    )
    for p, terms in enumerate(inverse.terms):
        for coordinate, coefficient in terms:
            matrix[p, coordinate] = coefficient
    exact = torch.einsum("pmn,po->mno", products.double(), matrix)
    magnitude = torch.einsum("pmn,po->mno", products.double().abs(), matrix.abs())
    regions = products.shape[1] // inverse.subtiles
    return streamed._assemble(exact, inverse, regions), streamed._assemble(
        magnitude, inverse, regions
    )


@pytest.mark.parametrize(
    "mask", [[False, False, False], [True, True, True], [True, False, True]]
)
@pytest.mark.parametrize("fallback", [False, True])
@torch.inference_mode()
def test_streamed_inverse_matches_exact_linear_form_with_rounding_bound(mask, fallback):
    arguments, shared, plan = fixture(mask, fallback=fallback)
    with elide_zero_rows() as old:
        products, before, trace = dense(*arguments, shared)
    with elide_zero_rows() as new:
        actual, work, current = streamed.multiply(*arguments, plan)
    assert old["selected_row_n128_windows"] == new["selected_row_n128_windows"]
    assert before["integer_partial_vectors"] == work["integer_partial_vectors"]
    for values, expected, inverse in zip(actual, products, plan.inverses):
        exact, magnitude = exact_inverse(expected, inverse)
        eps = torch.finfo(torch.float32).eps / 2
        gamma = len(inverse.terms) * eps / (1 - len(inverse.terms) * eps)
        assert ((values.double() - exact).abs() <= gamma * magnitude + 1e-300).all()
    assert all(torch.equal(value, current[key]) for key, value in trace.items())
    assert work["rhs_code_plane_gather_values"] == 0
    assert work["source_code_plane_gather_values"] == 0
    assert work["streamed_inverse_scalar_additions"] > 0


def test_only_selected_receiving_products_execute_without_an_observer_gemm(monkeypatch):
    arguments, shared, plan = fixture([True, False, True])
    original = streamed.product
    windows = []

    def checked(a, b):
        assert a.shape[0] == b.shape[0] == 1 and b.shape[-1] <= 128
        windows.append(a.shape[1])
        return original(a, b)

    monkeypatch.setattr(streamed, "product", checked)
    _, work, _ = streamed.multiply(*arguments, plan)
    assert sum(windows) == work["integer_partial_vectors"]
    assert work["proposed_int8_argument_panel_bytes"] < 2 * 1024**2
    assert work["proposed_int8_result_panel_bound_bytes"] < 2 * 1024**2
    assert work["materialized_return_output_bytes"] == 3 * 129 * 16 * 4


def test_empty_families_require_no_products_and_return_empty_spatial_outputs():
    arguments, _, plan = fixture([True, False, True])
    arguments = [value[:, :0] for value in arguments]
    result, work, _ = streamed.multiply(*arguments, plan)
    assert all(value.shape == (0, 129, 4, 4) for value in result)
    assert work["receiving_product_calls"] == 0
