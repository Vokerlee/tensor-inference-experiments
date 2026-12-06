from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from post_affine_control import encode, multiply
from post_control_batch_receiver import prepare_control, replay
from producer_batch_receiver import prepare
from raw_winograd_frontends import transform
from winograd_column_scatter import ColumnScatter, assemble_tiles


def old_products_with_declared_early_inverse(patches, prepared):
    """Legacy independent integer executor, explicitly the new association."""
    source = transform(patches, "fp32-direct").values
    output = np.empty((len(patches), prepared.outputs, 4, 4), np.float32)
    for panel in range(0, prepared.outputs, 128):
        width = min(128, prepared.outputs - panel)
        collector = ColumnScatter(
            groups=(prepared.channels + 255) // 256,
            windows=source.shape[1],
            outputs=width,
        )
        for group, first in enumerate(range(0, prepared.channels, 256)):
            left = encode(source[:, :, first : first + 256], mode="zero-point8")
            weights = np.stack(
                [prepared.banks[panel, first, plane].codes.T for plane in range(16)]
            ).astype(np.int8)
            part, _, _, _, _ = multiply(left, weights)
            scales = np.stack(
                [prepared.banks[panel, first, plane].steps for plane in range(16)]
            )
            part *= scales[:, None]
            for column in range(4):
                collector.push(group, column, part[np.arange(4) * 4 + column])
        result = assemble_tiles(collector.finish())
        if prepared.bias is not None:
            result += prepared.bias[None, panel : panel + width, None, None]
        output[:, panel : panel + width] = result
    return output


@pytest.mark.parametrize("channels,outputs", ((32, 128), (256, 129), (512, 128)))
def test_affine_receiver_preserves_legacy_source_products_and_stated_inverse(
    channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    patches = (
        torch.from_numpy(rng.normal(size=(2, channels, 6, 6)).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weight = rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32)
    bias = rng.normal(size=outputs).astype(np.float32)
    prepared = prepare(weight, bias)
    expected = old_products_with_declared_early_inverse(patches, prepared)
    actual = replay(patches, prepare_control(prepared), mode="zero-point8")
    np.testing.assert_array_equal(
        actual.output.view(np.uint32), expected.view(np.uint32)
    )
    assert actual.work["high_vectors"] == 0
    assert actual.work["peak_prepared_weight_sum_padded_bytes"] == 256 * len(
        prepared.banks
    )
    assert (
        sum(r["current_range_values"] for r in actual.source_statistics)
        == 16 * 8 * channels
    )


def test_byte_alignment_contract_rejects_unsupported_channel_tail():
    prepared = prepare(np.ones((128, 9, 3, 3), np.float32))
    with pytest.raises(ValueError, match="byte-aligned"):
        replay(
            np.ones((1, 9, 6, 6), np.float32),
            prepare_control(prepared),
            mode="zero-point8",
        )
