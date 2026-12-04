"""The actual probe retains distinguishing controls and exact tail-query traces."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_grn_producer_ranges import compare


def test_probe_distinguishes_lost_rounding_information_and_bf16_cast():
    x = np.zeros((2, 384), np.float32)
    x[0, 0], x[0, 1], x[0, 127], x[0, 255] = (
        1.25,
        np.nextafter(np.float32(1), np.float32(2)),
        127,
        254,
    )
    result, trace = compare(x, 8)
    assert result["direct_codes_equal"] and result["direct_exponents_equal"]
    assert result["controls"]["plain8_without_continuation"]["changed_codes"] == 2
    assert result["controls"]["bf16_cast_continuation"]["changed_codes"] == 1
    assert trace["exponents"].shape == (2, 2)
    assert trace["plain8_without_continuation-changed_by_row"].tolist() == [2, 0]
    assert result["producer_carrier_bytes"] == 2 * 3 * 148
    assert result["final_valid_byte_slot_bytes"] == 2 * (384 + 4)
    assert sum(result["code_histogram"]) == 2 * 512
