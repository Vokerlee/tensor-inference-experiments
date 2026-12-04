"""Exact output recovery, decoder requirements and a correlated-stream control."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from arithmetic_polarity import MODES, encode_stream, recover_integer_products


def test_whole_vector_recoding_preserves_existing_integer_products():
    rng = np.random.default_rng(20261204)
    q = rng.integers(-127, 128, (20, 256), dtype=np.int16)
    q[0] = 127
    q[1] = -127
    q[2] = 0
    w = rng.integers(-127, 128, (256, 17), dtype=np.int64)
    for mode in ("negate", "complement"):
        encoded, flags, totals = encode_stream(q, mode)
        dot = encoded.view(np.int8).astype(np.int64) @ w
        restored = recover_integer_products(dot, w, flags, mode)
        np.testing.assert_array_equal(restored, q.astype(np.int64) @ w)
        if mode == "negate":
            assert totals["changed_to_nonzero"] == totals["changed_to_zero"] == 0
    with pytest.raises(ValueError):
        recover_integer_products(dot, w, np.zeros((20, 256)), "segmented-bic8")


def test_segmented_bic_requires_lane_decoding_instead_of_one_output_sign():
    q = np.array([[1, 2], [-3, 0], [127, -127]], dtype=np.int16)
    encoded, flags, _ = encode_stream(q, "segmented-bic8")
    decoded = encoded ^ np.where(flags, 255, 0).astype(np.uint8)
    np.testing.assert_array_equal(decoded.view(np.int8), q)
    # Complementing only the first lane cannot use the all-lanes identity.
    assert -np.array([-2, 2]) @ np.array([3, 5]) - 8 != 13


def test_correlated_stream_benefit_and_independent_toggle_recount():
    q = np.tile(np.array([[127], [-127]], np.int16), (4, 256))
    _, _, raw = encode_stream(q, "raw")
    for mode in MODES:
        encoded, flags, counts = encode_stream(q, mode)
        independent = np.count_nonzero(
            np.unpackbits(encoded, axis=1)
            != np.unpackbits(
                np.vstack([np.zeros((1, 256), np.uint8), encoded[:-1]]), axis=1
            )
        )
        assert counts["payload_toggles"] == independent
        assert counts["tag_toggles"] == np.count_nonzero(
            flags != np.vstack([np.zeros_like(flags[:1]), flags[:-1]])
        )
        if mode == "negate":
            assert (
                counts["payload_toggles"] + counts["tag_toggles"]
                < raw["payload_toggles"] / 2
            )
