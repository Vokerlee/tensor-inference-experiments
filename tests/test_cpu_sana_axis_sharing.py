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


@pytest.mark.parametrize("axis", ["row", "column"])
@pytest.mark.parametrize("layout", ["early", "spatial", "vertical"])
def test_isolated_backend_reuses_stitching_and_single_preparation(axis, layout):
    from isolated_axis_receiver import (
        configured,
        prepare_shared,
        replay as isolated_replay,
    )

    torch.set_num_threads(2)
    rng = np.random.default_rng(59)
    values = torch.from_numpy(
        rng.standard_normal((1, 3, 8, 8), dtype=np.float32)
    ).bfloat16()
    weight = rng.standard_normal((5, 3, 3, 3), dtype=np.float32)
    bias = rng.standard_normal(5, dtype=np.float32)
    preparations = []

    def prepare_once(*args, **kwargs):
        preparations.append(1)
        return prepare_shared(*args, **kwargs)

    actual, work = convolution(
        values,
        weight,
        bias,
        axis=axis,
        mode="isolate-top",
        precombine=False,
        regions_per_batch=1,
        prepare_policy=prepare_once,
        run_policy=configured(layout),
    )
    padded = torch.nn.functional.pad(values, (1, 1, 1, 1))
    positions = [(y, x) for y in (0, 4) for x in (0, 4)]
    patches = (
        torch.stack([padded[0, :, y : y + 6, x : x + 6] for y, x in positions])
        .float()
        .numpy()
    )
    whole = isolated_replay(
        patches,
        prepare_shared(weight, bias, axis=axis),
        mode="isolate-top",
        layout=layout,
    )
    expected = torch.empty_like(actual)
    for i, (y, x) in enumerate(positions):
        expected[0, :, y : y + 4, x : x + 4] = torch.from_numpy(
            whole.output[i]
        ).bfloat16()
    assert torch.equal(actual, expected)
    assert len(preparations) == 1
    assert work["issued_vectors"] == whole.work["issued_vectors"]


@pytest.mark.parametrize("axis", ["row", "column"])
def test_packed_backend_reuses_weight_cache_and_preserves_region_stitching(axis):
    from packed_inverse_receiver import (
        prepare as packet_prepare,
        replay as packet_replay,
    )

    torch.set_num_threads(2)
    rng = np.random.default_rng(116)
    values = torch.from_numpy(
        rng.standard_normal((1, 128, 8, 8), dtype=np.float32)
    ).bfloat16()
    weight = rng.standard_normal((128, 128, 3, 3), dtype=np.float32)
    bias = rng.standard_normal(128, dtype=np.float32)
    actual, work = convolution(
        values,
        weight,
        bias,
        axis=axis,
        mode="isolate-fixed1",
        precombine=False,
        regions_per_batch=1,
        prepare_policy=packet_prepare,
        run_policy=packet_replay,
    )
    positions = [(y, x) for y in (0, 4) for x in (0, 4)]
    padded = torch.nn.functional.pad(values, (1, 1, 1, 1))
    patches = (
        torch.stack([padded[0, :, y : y + 6, x : x + 6] for y, x in positions])
        .float()
        .numpy()
    )
    prepared = packet_prepare(weight, bias, axis=axis)
    whole = packet_replay(patches, prepared, mode="isolate-fixed1")
    expected = torch.empty_like(actual)
    for i, (y, x) in enumerate(positions):
        expected[0, :, y : y + 4, x : x + 4] = torch.from_numpy(
            whole.output[i]
        ).bfloat16()
    assert torch.equal(actual, expected)
    assert work["issued_vectors"] == whole.work["issued_vectors"]
    assert work["derived_weight_code_bytes"] == whole.work["derived_weight_code_bytes"]
    assert work["new_weight_packet_contexts"] == len(prepared.packet_banks)
