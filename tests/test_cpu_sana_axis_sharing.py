from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpu_sana_axis_sharing import convolution, modified
from axis_batch_receiver import prepare, replay


def test_model_adapter_preserves_region_stitching_bias_and_bf16_retirement():
    rng = np.random.default_rng(57)
    values = torch.from_numpy(
        rng.standard_normal((1, 3, 8, 8), dtype=np.float32)
    ).bfloat16()
    weight = rng.standard_normal((5, 3, 3, 3), dtype=np.float32)
    bias = rng.standard_normal(5, dtype=np.float32)
    observed = []
    actual, work = convolution(
        values,
        weight,
        bias,
        axis="row",
        mode="range2.0",
        precombine=True,
        regions_per_batch=1,
        observe=observed.append,
    )
    padded = torch.nn.functional.pad(values, (1, 1, 1, 1))
    positions = [(y, x) for y in (0, 4) for x in (0, 4)]
    patches = (
        torch.stack([padded[0, :, y : y + 6, x : x + 6] for y, x in positions])
        .float()
        .numpy()
    )
    whole = replay(
        patches,
        prepare(weight, bias, axis="row", shared_weights=True),
        mode="range2.0",
        precombine=True,
    )
    expected = torch.empty_like(actual)
    for i, (y, x) in enumerate(positions):
        expected[0, :, y : y + 4, x : x + 4] = torch.from_numpy(
            whole.output[i]
        ).bfloat16()
    assert torch.equal(actual, expected)
    assert work["issued_vectors"] == whole.work["issued_vectors"]
    assert len(observed) == 4


def test_forward_is_restored_even_when_a_model_evaluation_raises():
    decoder = torch.nn.Sequential(torch.nn.Conv2d(3, 5, 3, padding=1).bfloat16())
    original = decoder[0].forward
    with pytest.raises(RuntimeError):
        with modified(decoder, ["0"], [], axis="row", mode="range2.0", precombine=True):
            raise RuntimeError("stop")
    assert decoder[0].forward == original
