"""Independent auditor accepts literal wire bytes and rejects changed codes."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_spatial_source_packets import audit_wire


def literal_packet():
    # Modes4/6/8/0, effective exponents-6/-8/-10, codes-8/-32/-127.
    packet = bytearray(128)
    packet[0] = 0x39
    packet[64:73] = bytes.fromhex("fafff8fff6ff082081")
    return dict(
        fine_codes=np.array([[[-127], [-127], [-127], [42]]], np.int8),
        fine_exponents=np.full((1, 4, 1), -10, np.int16),
        widths=np.array([[4, 6, 8, 0]], np.uint8),
        expected_coefficients=np.array(
            [[[[-0.125], [-0.125]], [[-127 / 1024], [0]]]], np.float32
        ),
        packet_arena=np.frombuffer(bytes(packet), np.uint8).copy(),
        packet_directory=np.frombuffer(bytes.fromhex("0000000080000000"), np.uint8),
    )


def test_literal_signed_codes_and_corruption_detection():
    arrays = literal_packet()
    result = audit_wire(arrays)
    assert result["checked_source_values"] == 4
    assert result["checked_retained_codes"] == 3
    assert result["zero_sign_changes"] == 0
    arrays["packet_arena"][70] ^= 1
    with pytest.raises(AssertionError):
        audit_wire(arrays)


def test_real_zero_equality_still_records_sign_erasure():
    arrays = literal_packet()
    arrays["expected_coefficients"][0, 1, 1, 0] = -0.0
    assert audit_wire(arrays)["zero_sign_changes"] == 1


def test_fine_codes_cannot_silently_change_representation():
    arrays = literal_packet()
    arrays["fine_codes"] = arrays["fine_codes"].astype(np.int16)
    with pytest.raises(AssertionError):
        audit_wire(arrays)
