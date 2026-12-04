"""Exact RNE ties, all widths, unsigned decode and missing/contradicted hints."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bounded_code_storage import pack, widths
from shared_zero_cohorts import quantize


@pytest.mark.parametrize("bits", range(2, 9))
def test_header_derived_widths_preserve_codes_with_mixed_scales_and_tail(bits):
    x = (
        np.random.default_rng(42)
        .uniform(-0.171875, 5, size=(7, 384))
        .astype(np.float32)
    )
    x[0] *= 0.1
    padded = np.pad(x, ((0, 0), (0, 128)))
    q, e = quantize(padded, bits)
    q = q[:, :384].copy()
    source = pack(q, e, bits=bits, lower_bound=-0.171875)
    assert source.codes().tobytes() == q.tobytes()
    expected = 0
    for g, count in enumerate((256, 128)):
        expected += int(
            (count * widths(e, bits, -0.171875)[:, g].astype(np.int64) // 8).sum()
        )
    assert source.payload.nbytes == expected
    assert source.payload_bytes == expected + e.nbytes + 12 + 5


def test_negative_half_tie_has_unsigned_zero_but_neighbor_needs_signed_fallback():
    q = np.zeros((1, 256), np.int8)
    e = np.zeros((1, 1), np.int16)
    assert widths(e, 5, -0.5).item() == 4
    assert pack(q, e, bits=5, lower_bound=-0.5).codes().tobytes() == q.tobytes()
    assert (
        widths(e, 5, float(np.nextafter(np.float32(-0.5), np.float32(-1)))).item() == 5
    )
    q[0, 0] = -1
    with pytest.raises(ValueError, match="contradicts negative"):
        pack(q, e, bits=5, lower_bound=0)


def test_missing_hint_never_elides_a_sign_or_adds_a_zero_point():
    q = np.tile(np.arange(-15, 16, dtype=np.int8), 9)[:256][None]
    e = np.zeros((1, 1), np.int16)
    result = pack(q, e, bits=5)
    assert result.payload.nbytes == 160
    assert result.codes().tobytes() == q.tobytes()
