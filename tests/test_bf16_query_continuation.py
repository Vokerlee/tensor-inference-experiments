from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_query_window import as_float32
from probe_bf16_query_continuation import analyze


@pytest.mark.parametrize("sign", [-1, 1])
def test_half_range_int8_query_needs_the_small_tail_and_charges_its_index(sign):
    values = np.array([[127, sign * 0.375, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    arrays, summary = analyze(values, 8)
    assert summary["clipped_queries"]["8"]["base_mismatches"] == 1
    assert summary["clipped_queries"]["8"]["extended_mismatches"] == 0
    assert summary["clipped_queries"]["4"]["base_mismatches"] == 0
    assert arrays["extra_count"].item() == 1
    assert summary["totals"]["sidecar_payload_bytes"] == 2
    assert summary["totals"]["index_storage_bytes"] == 6


def test_every_positive_bf16_maximum_at_half_range_boundary_queries():
    maximum = np.arange(1, 0x7F80, dtype=np.uint16)
    upper = np.maximum(maximum.astype(np.int32) - 1023, 0).astype(np.uint16)
    lower = np.maximum(maximum.astype(np.int32) - 1151, 0).astype(np.uint16)
    words = np.stack((maximum, upper, upper | 0x8000, lower,
                      np.minimum(lower + 1, maximum),
                      np.maximum(lower.astype(np.int32) - 1, 0).astype(np.uint16),
                      np.zeros_like(maximum), np.zeros_like(maximum)), axis=-1)
    _, summary = analyze(as_float32(words), 8)
    assert summary["clipped_queries"]["8"]["base_mismatches"] > 0
    assert summary["clipped_queries"]["8"]["extended_mismatches"] == 0
    assert summary["clipped_queries"]["4"]["base_mismatches"] == 0
