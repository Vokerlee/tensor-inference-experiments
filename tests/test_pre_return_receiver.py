from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_pre_return_roles import counts
from isolated_weight_receiver import prepare, replay as ordinary
from pre_return_receiver import replay


@pytest.mark.parametrize("layout", ["paired", "raw-scale"])
@pytest.mark.parametrize("axis", ["row", "column"])
@pytest.mark.parametrize(
    "channels,outputs", [(32, 7), (128, 129), (256, 7), (257, 129)]
)
def test_native_local_retirement_preserves_all_words_and_ordinary_array_work(
    layout, axis, channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels + outputs)
    patches = (
        torch.from_numpy(rng.standard_normal((2, channels, 6, 6), dtype=np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weight = (
        torch.from_numpy(
            rng.standard_normal((outputs, channels, 3, 3), dtype=np.float32)
        )
        .bfloat16()
        .float()
        .numpy()
    )
    if outputs == 129:
        weight[:128] = 0
    prepared = prepare(
        weight, rng.standard_normal(outputs, dtype=np.float32), axis=axis
    )
    expected = ordinary(patches, prepared, mode="isolate-fixed1", allow_packing=False)
    actual = replay(patches, prepared, mode="isolate-fixed1", layout=layout)
    np.testing.assert_array_equal(
        actual.output.view(np.uint32), expected.output.view(np.uint32)
    )
    assert actual.work["issued_vectors"] == expected.work["issued_vectors"]
    assert actual.work["fixed_return_vectors"] <= actual.work["issued_vectors"]
    assert actual.work["retained_plane_bytes"] == expected.work["retained_plane_bytes"]
    assert (
        actual.work["scalar_scale_multiplies"]
        == expected.work["scalar_scale_multiplies"]
    )
    assert actual.work["derived_weight_code_bytes"] == 0
    predicted = 0
    for current, previous in zip(actual.source_statistics, expected.source_statistics):
        assert all(current[k] == v for k, v in previous.items() if k != "packet_panels")
        flags = np.asarray(current["code_coordinate_active"], bool).reshape(4, 4, -1)
        for panel in current["pre_return_panels"]:
            support = flags & np.asarray(
                panel["weight_coordinate_active"], bool
            ).reshape(4, 4, 1)
            _, transferred = counts(
                support, np.asarray(current["mode"]), np.asarray(current["outlier"])
            )
            predicted += int(transferred.sum())
    assert actual.work["fixed_return_vectors"] == predicted
    assert actual.work["consumer_row_scratch_bytes"] <= 1024
    with pytest.raises(ValueError):
        replay(patches, prepared, mode="axis-late")


def test_invalid_layout_rejects_before_any_tensor_work():
    with pytest.raises(ValueError):
        replay(None, None, mode="isolate-fixed1", layout="unknown")
