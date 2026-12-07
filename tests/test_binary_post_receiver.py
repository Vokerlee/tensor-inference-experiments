from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from binary_precision_selection import POLICIES, select
from nested_binary_precision import prepare as shared_prepare
from post_control_batch_receiver import prepare_control, replay
from producer_batch_receiver import prepare
from raw_winograd_frontends import transform
from winograd_column_scatter import ColumnScatter, assemble_tiles


def direct_binary_output(patches, prepared, mode):
    """Dense integer numerical check with the same stated FP32 inverse order."""
    coefficient = transform(patches, "fp32-direct").values
    result = np.empty((len(patches), prepared.outputs, 4, 4), np.float32)
    for panel in range(0, prepared.outputs, 128):
        width = min(128, prepared.outputs - panel)
        collector = ColumnScatter(
            groups=(prepared.channels + 255) // 256,
            windows=coefficient.shape[1],
            outputs=width,
        )
        for group, first in enumerate(range(0, prepared.channels, 256)):
            selected = select(
                shared_prepare(coefficient[:, :, first : first + 256]), mode=mode
            )
            partial = []
            for plane in range(16):
                bank = prepared.banks[panel, first, plane]
                weights = bank.codes.T.astype(np.int8)
                integer = (
                    selected.codes[plane].astype(np.float64)
                    @ weights.astype(np.float64)
                ).astype(np.int32)
                value = integer.astype(np.float32) * selected.steps[plane, :, None]
                partial.append(value * bank.steps[None])
            partial = np.stack(partial)
            for column in range(4):
                collector.push(group, column, partial[np.arange(4) * 4 + column])
        value = assemble_tiles(collector.finish())
        if prepared.bias is not None:
            value += prepared.bias[None, panel : panel + width, None, None]
        result[:, panel : panel + width] = value
    return result


@pytest.mark.parametrize("mode", POLICIES)
@pytest.mark.parametrize("channels,outputs", ((32, 129), (256, 256), (512, 128)))
def test_shared_binary_batched_receiver_matches_dense_integer_check(
    mode, channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels + outputs)
    patches = (
        torch.from_numpy(rng.normal(size=(2, channels, 6, 6)).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weights = rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32)
    bias = rng.normal(size=outputs).astype(np.float32)
    base = prepare(weights, bias)
    result = replay(
        patches, prepare_control(base, mode=mode), mode=mode, record_rows=True
    )
    expected = direct_binary_output(patches, base, mode)
    np.testing.assert_array_equal(
        result.output.view(np.uint32), expected.view(np.uint32)
    )
    assert (
        result.work["high_vectors"]
        == result.work["peak_prepared_weight_sum_bytes"]
        == 0
    )
    values = 16 * 8 * channels
    assert (
        result.work["actual_encoding_values"]
        == result.work["fp32_bit_decoded_values"]
        == values
    )
    assert result.work["integer_query_values"] == 2 * values
    assert result.work["source_sparse_count_and_entry_bytes"] == 2 * sum(
        int(row["selected_degree"].sum()) for row in result.source_rows
    )
    assert result.work["source_header_logical_bytes"] == sum(
        row["steps"]["shape"][0] * row["steps"]["shape"][1]
        for row in result.source_statistics
    ) * (1 if mode == "binary8" else 2)
