from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_partial_inventory import PartialInventory


def test_streaming_widths_and_aligned_metadata_are_not_payload_only():
    source = np.ones((5, 256), np.int8)
    dots = np.zeros((5, 128), np.int32)
    dots[:, 0] = [0, -32768, 32767, 32768, -8388608]
    inventory = PartialInventory()
    inventory.observe_numpy(source, dots, 128)
    row = inventory.summary()
    assert row["raw_frame_vectors"] == 5
    assert row["raw_zero_frame_vectors"] == 1
    assert row["raw_int16_frame_vectors"] == 3
    assert row["raw_int24_frame_vectors"] == 5
    assert row["raw_hypothetical_frame_payload_bytes"] == 3 * 256 + 2 * 384
    assert row["raw_hypothetical_64byte_aligned_with_mode_bytes"] == 3 * 320 + 2 * 448
    expected = np.zeros(33, np.int64)
    expected[[1, 16, 17, 24]] = [1, 2, 1, 1]
    np.testing.assert_array_equal(row["raw_frame_signed_width_histogram"], expected)


def test_exact_source_factor_and_negative_extreme():
    source = np.full((2, 256), -128, np.int8)
    dots = np.full((2, 128), -65536, np.int32)
    inventory = PartialInventory()
    inventory.observe_numpy(source, dots, 128)
    row = inventory.summary()
    assert row["nonzero_source_common_power2_histogram"][7] == 2
    assert row["raw_int16_frame_vectors"] == 0
    assert row["normalized_int16_frame_vectors"] == 2
    dots[0, 0] += 1
    with pytest.raises(ArithmeticError, match="factor"):
        PartialInventory().observe_numpy(source, dots, 128)


def test_counts_compose_without_retaining_or_mutating_arrays():
    source = np.ones((2, 256), np.int8)
    source[0] = 0
    dots = np.zeros((2, 256), np.int32)
    dots[1, 0] = 65536
    source.setflags(write=False)
    dots.setflags(write=False)
    all_rows = PartialInventory()
    all_rows.observe_numpy(source, dots, 129)
    sliced = PartialInventory()
    for row in range(2):
        sliced.observe_numpy(source[row : row + 1], dots[row : row + 1], 129)
    a, b = all_rows.summary(), sliced.summary()
    a.pop("integer_product_calls")
    b.pop("integer_product_calls")
    assert a == b
    assert a["zero_source_rows"] == 1
    assert a["valid_integer_values"] == 258
    assert not any(
        isinstance(v, np.ndarray) and v.shape in (source.shape, dots.shape)
        for v in vars(all_rows).values()
    )


@pytest.mark.parametrize("dtype", [np.int8, np.int64, np.float32])
def test_reject_incorrect_dot_storage(dtype):
    with pytest.raises(ValueError):
        PartialInventory().observe_numpy(
            np.ones((1, 256), np.int8), np.ones((1, 128), dtype), 128
        )
