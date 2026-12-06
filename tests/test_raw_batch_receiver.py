from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_batch_receiver import prepare
from raw_batch_receiver import replay
from raw_winograd_frontends import transform
from raw_winograd_receiver import evaluate
from winograd_reference import transform_weights, transforms


def test_direct_raw_batch_matches_existing_integer_reference():
    torch.set_num_threads(2)
    rng = np.random.default_rng(77)
    patches = (
        torch.from_numpy(rng.normal(size=(2, 257, 6, 6)).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weights = rng.normal(size=(129, 257, 3, 3)).astype(np.float32)
    bias = rng.normal(size=129).astype(np.float32)
    expected, _, _ = evaluate(
        transform(patches, "fp32-direct").values,
        transform_weights(
            torch.from_numpy(weights), transforms(2, dtype=torch.float32)
        ).numpy(),
        bias,
    )
    actual = replay(patches, prepare(weights, bias))
    np.testing.assert_array_equal(
        actual.output.view(np.uint32), expected["scatter"].view(np.uint32)
    )
    assert actual.work["high_vectors"] == 0
