from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from post_control_batch_receiver import prepare_control
from producer_batch_receiver import prepare
from range_carry_batch_receiver import POLICIES, encode_source, replay
from range_carry_precision import multiply
from raw_winograd_frontends import transform
from winograd_column_scatter import ColumnScatter, assemble_tiles


@pytest.mark.parametrize("mode", POLICIES)
@pytest.mark.parametrize("channels,outputs", ((32, 128), (256, 129), (512, 128)))
def test_complete_receiver_matches_old_products_under_declared_early_inverse(
    mode, channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    patches = (
        torch.from_numpy(rng.normal(size=(2, channels, 6, 6)).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    base = prepare(
        rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32),
        rng.normal(size=outputs).astype(np.float32),
    )
    actual = replay(patches, prepare_control(base), mode=mode, record_rows=True)
    source = transform(patches, "fp32-direct").values
    expected = np.empty_like(actual.output)
    for panel in range(0, outputs, 128):
        width = min(128, outputs - panel)
        collector = ColumnScatter(
            groups=(channels + 255) // 256, windows=8, outputs=width
        )
        for g, first in enumerate(range(0, channels, 256)):
            choice, _, _ = encode_source(source[:, :, first : first + 256], mode=mode)
            weights = np.stack(
                [base.banks[panel, first, p].codes.T for p in range(16)]
            ).astype(np.int8)
            partial, _, _ = multiply(choice, weights, threshold=POLICIES[mode][0])
            scales = np.stack([base.banks[panel, first, p].steps for p in range(16)])
            partial *= scales[:, None]
            for col in range(4):
                collector.push(g, col, partial[np.arange(4) * 4 + col])
        result = assemble_tiles(collector.finish())
        result += base.bias[None, panel : panel + width, None, None]
        expected[:, panel : panel + width] = result
    np.testing.assert_array_equal(
        actual.output.view(np.uint32), expected.view(np.uint32)
    )
    assert actual.work["high_vectors"] == 0
    assert actual.work["peak_prepared_weight_sum_padded_bytes"] == 256 * len(base.banks)
    for row in actual.source_rows:
        chosen = row["selected_degree"] > 0
        np.testing.assert_array_equal(
            row["selected_center"], np.where(chosen, 0, row["coarse_center"])
        )
