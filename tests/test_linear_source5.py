from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpu_int8_matrix import prepare_weights
from linear_source5 import encode
from lowbit_extension_torch import linear


def test_direct_scale_is_containing_and_codes_are_from_original_values_with_tail():
    x = np.array([[0, 0.7, -1.1, 2.8, -3.2]], np.float32)
    result = encode(x, outputs=5, policy="linear5")
    exact = float(np.max(np.abs(x))) / 15
    step = np.float32(exact)
    if float(step) < exact:
        step = np.nextafter(step, np.float32(np.inf))
    assert result.steps.item() == step
    expected = [round(float(np.float32(v / step))) for v in x[0]]
    np.testing.assert_array_equal(result.codes[0, 0, :5], expected)
    assert not result.codes[0, 0, 5:].any()
    assert result.counts["proposed_source_layout_bytes"] == 9


def test_linear5_feeds_the_same_integer_graph_with_a_nonbinary_source_scale():
    torch.set_num_threads(2)
    rng = np.random.default_rng(59)
    x = rng.normal(size=(3, 390)).astype(np.float32)
    q = rng.integers(-127, 128, (5, 2, 256), dtype=np.int16).astype(np.int8)
    q[:, 1, 134:] = 0
    ws = rng.uniform(0.002, 0.02, (5, 2)).astype(np.float32)
    weights = prepare_weights(q, ws)
    result, record = linear(
        torch.from_numpy(x), weights, None, "linear5", encoder=encode
    )
    source = encode(x, outputs=5, policy="linear5")
    expected = np.zeros((3, 5), np.float32)
    for g in range(2):
        dot = source.codes[:, g].astype(np.int64) @ q[:, g].astype(np.int64).T
        expected += (dot.astype(np.float32) * ws[:, g]) * source.steps[:, g, None]
    np.testing.assert_array_equal(result.numpy(), expected)
    assert record["integer_group_products"] == 6
    assert record["source_step_output_multiplies"] == 30
