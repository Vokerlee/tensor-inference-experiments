from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from isolated_axis_receiver import prepare_shared, replay_many, source_encoding
from raw_winograd_frontends import transform
from winograd_column_scatter import ColumnScatter, assemble_tiles


@pytest.mark.parametrize("axis", ["row", "column"])
@pytest.mark.parametrize("channels,outputs", [(17, 7), (257, 129)])
def test_matched_layouts_use_the_same_dots_and_match_wide_early_oracle(
    axis, channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    patches = (
        torch.from_numpy(rng.normal(size=(1, channels, 6, 6)).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weight = (
        torch.from_numpy(rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    bias = rng.normal(size=outputs).astype(np.float32)
    prepared = prepare_shared(weight, bias, axis=axis)
    source = transform(patches, "fp32-horizontal").values
    for mode in (
        "weight-axis",
        "axis-late",
        "isolate-top",
        "isolate-fixed1",
        "isolate-r2",
        "isolate-r4",
    ):
        actual = replay_many(patches, prepared, mode=mode)
        expected = np.empty_like(actual["early"].output)
        for panel in range(0, outputs, 128):
            n = min(128, outputs - panel)
            reference = ColumnScatter(
                groups=(channels + 255) // 256, windows=4, outputs=n
            )
            for group, first in enumerate(range(0, channels, 256)):
                encoded, _, _ = source_encoding(
                    source[:, :, first : first + 256], mode, axis
                )
                for j in range(4):
                    values = []
                    for i in range(4):
                        plane = 4 * i + j
                        bank = prepared.banks[panel, first, plane]
                        value = (
                            encoded.codes[plane].astype(np.int64)
                            @ bank.codes.astype(np.int64).T
                        ).astype(np.float32)
                        value = value * encoded.steps[plane, :, None]
                        values.append(value * bank.steps[None])
                    reference.push(group, j, np.stack(values))
            windows = reference.finish()
            if axis == "row":
                windows = windows.swapaxes(-1, -2)
            expected[:, panel : panel + n] = (
                assemble_tiles(windows) + bias[None, panel : panel + n, None, None]
            )
        np.testing.assert_array_equal(
            actual["early"].output.view(np.uint32), expected.view(np.uint32)
        )
        for layout, value in actual.items():
            delta = np.linalg.norm((value.output - expected).astype(np.float64))
            assert delta <= 1e-6 * max(np.linalg.norm(expected.astype(np.float64)), 1)
            assert (
                value.work["issued_vectors"] == actual["early"].work["issued_vectors"]
            )
            assert (
                value.work["software_integer_matmul_calls"]
                == actual["early"].work["software_integer_matmul_calls"]
            )
            assert value.source_statistics == actual["early"].source_statistics
            assert value.work["main_planes"] == (7 if layout == "vertical" else 6)
        if mode == "isolate-fixed1":
            assert (
                actual["spatial"].work["scalar_scale_multiplies"]
                < actual["early"].work["scalar_scale_multiplies"]
            )


def test_rejects_duplicate_layouts_and_unshared_weights():
    from axis_batch_receiver import prepare

    weight = np.ones((3, 2, 3, 3), np.float32)
    prepared = prepare(weight, axis="row", shared_weights=False)
    with pytest.raises(ValueError):
        replay_many(np.ones((1, 2, 6, 6), np.float32), prepared, mode="isolate-top")
    with pytest.raises(ValueError):
        replay_many(
            np.ones((1, 2, 6, 6), np.float32),
            prepare_shared(weight, None, axis="row"),
            mode="isolate-top",
            layouts=("early", "early"),
        )
