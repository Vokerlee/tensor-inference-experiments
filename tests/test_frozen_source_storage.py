from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_frozen_source_storage import storage_record


def test_bf16_exactness_preserves_sign_of_zero_and_channel_tail():
    values = np.array([0.0, -0.0, 1.5, -2.0], np.float32).reshape(1, 1, 2, 2)
    result = storage_record(values)
    assert result["bf16_bit_exact"] and result["lossless_bf16_logical_bytes"] == 8
    assert result["bf16_exact_producer128_cells"] == result["producer128_cells"] == 4
    assert result["negative_zero_values"] == 1


def test_low_mantissa_bit_rejects_lossless_bf16_without_claiming_rounding_error():
    values = np.ones((1, 129, 1, 1), np.float32)
    values[0, 128, 0, 0] = np.nextafter(np.float32(1), np.float32(2))
    result = storage_record(values)
    assert (
        not result["bf16_bit_exact"] and result["lossless_bf16_logical_bytes"] is None
    )
    assert result["non_bf16_exact_values"] == 1
    assert (
        result["bf16_exact_producer128_cells"] == 1 and result["producer128_cells"] == 2
    )
    with pytest.raises(ValueError):
        storage_record(np.full((1, 1, 1, 1), np.inf, np.float32))
