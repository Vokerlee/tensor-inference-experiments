from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpu_int8_matrix import linear, linear_steps, prepare_weights
from integer_partial_inventory import PartialInventory


@pytest.mark.parametrize("nonbinary_source", [False, True])
def test_observation_adds_no_products_and_preserves_every_output_bit(
    monkeypatch, nonbinary_source
):
    a = np.zeros((3, 2, 256), np.int8)
    a[0] = 8
    a[1, :, 0] = 1
    b = np.full((5, 2, 256), 127, np.int8)
    weights = prepare_weights(b, np.full((5, 2), 0.003, np.float32))
    scale = (
        np.full((3, 2), 0.007, np.float32)
        if nonbinary_source
        else np.full((3, 2), -8, np.int16)
    )
    operation = linear_steps if nonbinary_source else linear
    expected = operation(a, scale, weights).numpy().copy()
    collector = PartialInventory()
    original = torch._int_mm
    calls = []

    def tracked(left, right):
        result = original(left, right)
        oracle = left.numpy().astype(np.int64) @ right.numpy().astype(np.int64)
        np.testing.assert_array_equal(result.numpy(), oracle)
        calls.append(1)
        return result

    monkeypatch.setattr(torch, "_int_mm", tracked)
    actual = operation(a, scale, weights, observer=collector.observe).numpy()
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    assert len(calls) == 2
    stats = collector.summary()
    assert stats["source_rows"] == 6 and stats["zero_source_rows"] == 2
    assert stats["raw_frame_vectors"] == stats["normalized_frame_vectors"] == 6
    assert stats["raw_int16_frame_vectors"] == 4
    assert stats["normalized_int16_frame_vectors"] == 6
    assert stats["valid_integer_values"] == 30
    assert stats["padded_integer_values"] == 6 * 128
    assert stats["nonzero_source_common_power2_histogram"] == [2, 0, 0, 2, 0, 0, 0, 0]


def test_signed_width_boundaries_and_tail_slots_are_distinguished():
    source = torch.ones((2, 256), dtype=torch.int8)
    source[1] = 2
    dots = torch.zeros((2, 128), dtype=torch.int32)
    dots[:, 0] = torch.tensor([-32768, 32768], dtype=torch.int32)
    collector = PartialInventory()
    collector.observe(source, dots, 5)
    result = collector.summary()
    assert result["raw_frame_signed_width_histogram"][16:18] == [1, 1]
    assert result["normalized_int16_frame_vectors"] == 2
    assert result["valid_integer_values"] == 10
    assert result["fixed_fp32_interface_capacity_bytes"] == 1024
    assert result["raw_hypothetical_frame_payload_bytes"] == 640
    assert result["raw_hypothetical_64byte_aligned_with_mode_bytes"] == 768


def test_an_inconsistent_integer_product_cannot_receive_a_free_source_shift():
    source = torch.full((1, 256), 8, dtype=torch.int8)
    dots = torch.ones((1, 128), dtype=torch.int32)
    with pytest.raises(ArithmeticError):
        PartialInventory().observe(source, dots, 128)
