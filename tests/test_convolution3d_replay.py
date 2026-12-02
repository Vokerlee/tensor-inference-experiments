"""Independent inverse maps, FP64 references and corruption controls."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convolution3d_replay import SCHEMES, check_inverse, reference
from convolution3d_runtime import encode_source, inverse, multiply, prepare


@pytest.mark.parametrize("kind", SCHEMES)
def test_independent_inverse_accepts_both_runtime_graphs_and_rejects_corruption(kind):
    rng = np.random.default_rng(91723)
    source = torch.from_numpy(rng.normal(size=(2, 3, 4, 6, 6)).astype(np.float32))
    weight = torch.from_numpy(rng.normal(size=(5, 3, 3, 3, 3)).astype(np.float32))
    bias = rng.normal(size=5).astype(np.float32)
    plan = prepare(weight, kind)
    products, _ = multiply(encode_source(source, plan), plan)
    graphs = (
        ("default", "temporal-factorized") if plan.factored_inverse else ("default",)
    )
    for graph in graphs:
        value = (
            inverse(products, plan, 2).numpy()
            if graph == "default"
            else inverse(products, plan, 2, graph=graph).numpy()
        )
        value = value + bias[None, :, None, None, None]
        result = check_inverse(products.numpy(), kind, 2, bias, value)
        assert result["inverse_values"] == 320
        assert result["maximum_inverse_envelope_fraction"] <= 1
        broken = value.copy()
        broken[1, 3, 1, 2, 3] += 100
        with pytest.raises(ValueError, match="rounding envelope"):
            check_inverse(products.numpy(), kind, 2, bias, broken)
    with pytest.raises(ValueError):
        check_inverse(products.numpy(), kind, 2, bias[:1], value)
    with pytest.raises(ValueError):
        check_inverse(products.numpy().astype(np.float64), kind, 2, bias, value)


def test_fp64_reference_checks_coordinates_bias_and_detects_changed_values():
    rng = np.random.default_rng(91723)
    source = rng.normal(size=(2, 3, 4, 6, 6)).astype(np.float32)
    weight = rng.normal(size=(5, 3, 3, 3, 3)).astype(np.float32)
    bias = rng.normal(size=5).astype(np.float32)
    actual = functional.conv3d(
        torch.from_numpy(source).double(),
        torch.from_numpy(weight).double(),
        torch.from_numpy(bias).double(),
    ).numpy()
    assert reference(source, weight, bias, actual) == 320
    actual[1, 2, 0, 3, 2] += 1e-5
    with pytest.raises(ValueError, match="reference differs"):
        reference(source, weight, bias, actual)
