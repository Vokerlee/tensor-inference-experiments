from pathlib import Path
from dataclasses import replace
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpu_int8_matrix import prepare_weights
from lowbit_extension import encode
from lowbit_extension_torch import changed_linears, linear


def test_injected_encoder_changes_the_actual_receiving_product():
    weights = prepare_weights(
        np.ones((5, 1, 256), np.int8), np.ones((5, 1), np.float32)
    )

    def opposite(values, **kwargs):
        encoded = encode(values, **kwargs)
        return replace(encoded, codes=-encoded.codes)

    values = torch.ones((1, 256))
    actual, _ = linear(values, weights, None, "uniform5", encoder=opposite)
    np.testing.assert_array_equal(actual.numpy(), -256)


@pytest.mark.parametrize(
    "policy", ["uniform4", "uniform5", "uniform6", "uniform8", "fixed8", "width16"]
)
def test_true_integer_products_match_independent_int64_ordered_retirement(policy):
    torch.set_num_threads(2)
    rng = np.random.default_rng(59)
    x = rng.normal(size=(1, 2, 3, 390)).astype(np.float32)
    q = rng.integers(-127, 128, size=(5, 2, 256), dtype=np.int16).astype(np.int8)
    q[:, 1, 134:] = 0
    steps = rng.uniform(0.001, 0.01, size=(5, 2)).astype(np.float32)
    weights = prepare_weights(q, steps)
    bias = rng.normal(size=5).astype(np.float32)
    output, counts = linear(
        torch.from_numpy(x), weights, torch.from_numpy(bias), policy
    )
    encoded = encode(x.reshape(-1, 390), outputs=5, policy=policy)
    expected = np.zeros((6, 5), np.float32)
    for g in range(2):
        dot = encoded.codes[:, g].astype(np.int64) @ q[:, g].astype(np.int64).T
        expected += np.ldexp(
            dot.astype(np.float32) * steps[:, g], encoded.exponents[:, g, None]
        )
    expected += bias
    np.testing.assert_array_equal(output.numpy().reshape(6, 5), expected)
    assert counts["mathematical_macs"] == 6 * 390 * 5
    assert counts["integer_group_products"] == 12


def test_model_forward_is_restored_even_when_the_body_raises():
    layer = torch.nn.Linear(256, 5)
    bank = {
        "layer": prepare_weights(
            np.ones((5, 1, 256), np.int8), np.ones((5, 1), np.float32)
        )
    }
    original = layer.forward
    records = {}
    with pytest.raises(RuntimeError):
        with changed_linears({"layer": layer}, bank, "fixed8", records):
            assert layer(torch.ones((2, 256))).shape == (2, 5)
            raise RuntimeError("restore")
    assert layer.forward == original
    assert records["layer"]["calls"] == 1
