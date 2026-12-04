"""Independent byte decoding handles tail escapes and rejects inconsistent data."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ltx_source_storage import decode_reference, step_for
from bf16_quantizer_storage import encode, decode


def test_integer_byte_decoder_restores_subnormal_and_negative_zero_tails():
    value = np.zeros((1, 256), dtype=np.float32)
    value[0, :3] = (np.array([5, 0x8000, 0x42FE], dtype=np.uint32) << 16).view(
        np.float32
    )
    encoded = encode(value, lossless=True)
    saved = {
        name: getattr(encoded, name)
        for name in ("payload", "maxima", "tail_offsets", "tails")
    }
    original, compact = decode_reference(saved, value.shape)
    assert original.tobytes() == value.tobytes()
    assert compact.tobytes() == decode(encode(value)).tobytes()
    corrupted = {name: array.copy() for name, array in saved.items()}
    corrupted["tails"][0] = 0x42FF
    with pytest.raises(ValueError, match="discarded tail"):
        decode_reference(corrupted, value.shape)


def test_independent_scale_reference_observes_exact_boundaries_at_multiple_widths():
    for bits in range(2, 9):
        maximum = np.float32(2 ** (bits - 1) - 1)
        for fmt in ("pot", "dyadic3", "linear"):
            assert step_for(float(maximum), fmt, bits) == 1
        assert step_for(float(maximum * 1.125), "dyadic3", bits) == 1.125
