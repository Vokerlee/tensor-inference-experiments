from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_sparse_sign_extension import parse_headers


def test_independent_parser_checks_codes_scale_order_and_trailing_data():
    codes = np.array([[[-255, 0, 255], [1, -1, 0]]], np.int32)
    steps = np.array([[0.5, 2]], np.float32)
    raw = struct.pack("<fB", 0.5, 2) + bytes([0, 2]) + struct.pack("<fB", 2, 0)
    payload = np.frombuffer(raw, np.uint8)
    low, flags = parse_headers(codes, steps, payload, np.array([[2, 0]], np.uint8))
    np.testing.assert_array_equal(low, [[[1, 0, -1], [1, -1, 0]]])
    assert flags.sum() == 2
    for broken in [
        raw[:-1],
        raw + b"\x00",
        raw[:5] + bytes([2, 0]) + raw[7:],
        struct.pack("<fB", 1, 2) + raw[5:],
    ]:
        with pytest.raises((ValueError, AssertionError)):
            parse_headers(
                codes,
                steps,
                np.frombuffer(broken, np.uint8),
                np.array([[2, 0]], np.uint8),
            )
