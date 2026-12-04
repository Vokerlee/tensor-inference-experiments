"""Matched source byte ledgers and fixed-statistic gained-error diagnostics."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_grn_affine_source import CASES, errors, reconstruct


def test_all_declared_controls_roundtrip_their_byte_payload_and_charge_headers():
    values = np.tile(np.linspace(-0.17, 8, 384, dtype=np.float32), (3, 1))
    for case in CASES:
        decoded, codes, arrays, size = reconstruct(values, case)
        assert decoded.shape == values.shape == codes.shape
        assert np.isfinite(decoded).all()
        assert arrays["payload"].dtype == np.uint8
        assert size == sum(x.nbytes for x in arrays.values())
        bits = 4 if "affine" in case else int(case[-1])
        assert arrays["payload"].nbytes == 3 * 384 * bits // 8
    _, _, _, affine_bytes = reconstruct(values, "pot-affine4-c128")
    _, _, _, symmetric_bytes = reconstruct(values, "pot-s5")
    assert affine_bytes == 3 * (192 + 12 + 4)
    assert symmetric_bytes == 3 * (240 + 4)


def test_gained_error_is_only_the_declared_fixed_channel_gain_component():
    values = np.array([[1, 2], [-1, -3]], np.float32)
    decoded = values + np.array([[0.25, -0.5], [1, -0.25]], np.float32)
    result = errors(values, decoded, np.array([2, -3], np.float32))
    np.testing.assert_array_equal(result["squared_error_by_row"], [0.3125, 1.0625])
    np.testing.assert_array_equal(result["gained_squared_error_by_row"], [2.5, 4.5625])
