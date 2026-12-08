from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from isolated_axis_receiver import MODES, replay as ordinary
from packed_inverse_receiver import prepare, replay


@pytest.mark.parametrize("axis", ["row", "column"])
@pytest.mark.parametrize(
    "channels,outputs", [(32, 7), (64, 128), (128, 129), (256, 7), (257, 129)]
)
def test_packed_cpu_outputs_match_same_grid_stream_word_for_word(
    axis, channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    patches = (
        torch.from_numpy(rng.standard_normal((1, channels, 6, 6), dtype=np.float32))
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
    for mode in MODES:
        configured = replace(prepared, packet_banks={})
        expected = ordinary(patches, prepared, mode=mode, layout="spatial")
        actual = replay(patches, configured, mode=mode)
        np.testing.assert_array_equal(
            actual.output.view(np.uint32), expected.output.view(np.uint32)
        )
        assert (
            actual.work["original_supported_vectors"] == expected.work["issued_vectors"]
        )
        assert actual.work["issued_vectors"] <= expected.work["issued_vectors"]
        assert actual.work["packet_return_vectors"] == actual.work["issued_vectors"]
        assert actual.work["main_planes"] == 6
        if channels == 128 and mode == "isolate-fixed1":
            assert actual.work["issued_vectors"] < expected.work["issued_vectors"]
        repeated = replay(patches, configured, mode=mode)
        np.testing.assert_array_equal(
            repeated.output.view(np.uint32), actual.output.view(np.uint32)
        )
        assert repeated.work["new_weight_packet_contexts"] == 0


def test_full_sharing_and_fixed_isolate1_reuse_prepared_contexts_without_requantization():
    torch.set_num_threads(2)
    rng = np.random.default_rng(110)
    patches = (
        torch.from_numpy(rng.standard_normal((1, 128, 6, 6), dtype=np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weight = rng.standard_normal((128, 128, 3, 3), dtype=np.float32)
    prepared = prepare(weight, axis="row")
    full = replay(patches, prepared, mode="axis-late")
    before = len(prepared.packet_banks)
    fixed = replay(patches, prepared, mode="isolate-fixed1")
    assert before > 0 and len(prepared.packet_banks) == before
    assert fixed.work["new_weight_packet_contexts"] == 0
    assert full.work["issued_vectors"] == fixed.work["issued_vectors"]
    assert all(not bank.flags.writeable for bank in prepared.packet_banks.values())
