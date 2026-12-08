"""Independent wide dequantized products, structural zeros and array tails."""

from math import ceil
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_winograd_receiver import prepare, replay
from winograd_error_observer import restore_products, subtile_inputs
from winograd_one_axis import inverse_outputs, transform_inputs


def bf16(value):
    return torch.as_tensor(value).bfloat16().float().numpy()


def wide_control(patches, prepared):
    source = torch.from_numpy(patches)
    if prepared.method == "one-axis":
        selected = torch.cat(
            [source[:, :, y : y + 4, x : x + 3] for y in (0, 2) for x in range(4)]
        )
        lhs = transform_inputs(selected).bfloat16().double()
    else:
        lhs = subtile_inputs(source, int(prepared.method[-1])).bfloat16().double()
    # Wide direct coordinate products independently check all K contributions;
    # their different FP64 association is not a target bit-exact reference.
    raw = torch.bmm(lhs, prepared.coefficients.double())
    if prepared.method == "one-axis":
        pieces = inverse_outputs(raw)
        output = (
            pieces.reshape(2, 4, len(patches), prepared.outputs, 2, 1)
            .permute(2, 3, 0, 4, 1, 5)
            .reshape(len(patches), prepared.outputs, 4, 4)
        )
    else:
        output = restore_products(raw, int(prepared.method[-1]))
    if prepared.bias is not None:
        output += torch.from_numpy(prepared.bias).double()[None, :, None, None]
    return output.numpy()


@pytest.mark.parametrize("method", ["f2", "f4", "one-axis"])
@pytest.mark.parametrize("channels,outputs", [(32, 7), (129, 129), (257, 7)])
def test_wide_product_reference_and_fixed_k_n_tail_counts(method, channels, outputs):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    patches = bf16(rng.standard_normal((2, channels, 6, 6), dtype=np.float32))
    weight = bf16(
        rng.standard_normal((outputs, channels, 3, 3), dtype=np.float32)
        / np.float32(np.sqrt(channels))
    )
    bias = bf16(rng.standard_normal(outputs, dtype=np.float32))
    prepared = prepare(weight, bias, method=method)
    actual = replay(patches, prepared)
    expected = wide_control(patches, prepared)
    assert np.linalg.norm(actual.output - expected) / np.linalg.norm(expected) < 1e-5
    assert np.max(np.abs(actual.output - expected)) < 1e-3
    planes, windows, reduction = (
        (4, 16, 3 * channels)
        if method == "one-axis"
        else (36, 2, channels)
        if method == "f4"
        else (16, 8, channels)
    )
    vectors = planes * windows * ceil(reduction / 128) * ceil(outputs / 128)
    work = actual.work
    predicted = macs = programmed = 0
    for group in actual.source_statistics:
        k = min(128, reduction - group["channel_start"])
        support = np.asarray(group["source_coordinate_active"], bool)
        for panel in group["panels"]:
            n = min(128, outputs - panel["panel_start"])
            active = (
                support & np.asarray(panel["weight_coordinate_active"], bool)[:, None]
            )
            predicted += int(active.sum())
            macs += int(active.sum()) * k * n
            programmed += int(active.any(axis=1).sum()) * 2 * k * n
    assert (
        work["issued_vectors"] == work["fixed_return_vectors"] == predicted <= vectors
    )
    assert work["valid_macs"] == macs <= planes * windows * reduction * outputs
    assert work["padded_argument_bytes"] == predicted * 256
    assert work["fixed_fp32_return_bytes"] == predicted * 512
    assert work["prepared_bank_payload_bytes"] == 2 * planes * reduction * outputs
    assert work["programmed_weight_payload_bytes"] == programmed
    assert work["peak_coordinate_accumulator_bytes"] == 4 * planes * windows * min(
        128, outputs
    )
    assert (
        work["retained_plane_bytes"]
        == work["peak_coordinate_accumulator_bytes"] + work["peak_spatial_result_bytes"]
    )
    assert work["policy_matrix_products"] == 0


@pytest.mark.parametrize("method", ["f2", "f4", "one-axis"])
def test_source_and_weight_zeros_skip_products_without_inspecting_results(method):
    patches = np.ones((2, 32, 6, 6), np.float32)
    patches[0] = 0
    weight = np.zeros((129, 32, 3, 3), np.float32)
    prepared = prepare(weight, method=method)
    actual = replay(patches, prepared)
    assert (
        actual.work["issued_vectors"]
        == actual.work["software_float32_matmul_calls"]
        == 0
    )
    np.testing.assert_array_equal(actual.output.view(np.uint32), 0)
    assert actual.work["scalar_zero_synthesis"] > 0
    with pytest.raises(ValueError):
        replay(patches, prepared, mode="isolate-fixed1")
    with pytest.raises(ValueError):
        prepare(weight, method="unsupported")
