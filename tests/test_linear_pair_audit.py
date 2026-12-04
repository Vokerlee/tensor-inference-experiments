"""Independent interval/table certificate, byte reader and malformed-data tests."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from linear_pair_audit import certificate, reference_codes
from linear_pair_storage import base_table, encode
from test_linear_pair_storage import direct


@pytest.mark.parametrize("width", range(2, 8))
def test_rational_interval_certificate_matches_pure_integer_table(width):
    proof = certificate(width)
    assert proof["fine_codes_checked"] == 255
    assert base_table(width).tolist() == proof["base_table"]


@pytest.mark.parametrize("width", range(2, 8))
def test_independent_byte_decode_matches_direct_fp32_queries(width):
    rng = np.random.default_rng(42)
    source = rng.normal(size=(4, 512)).astype(np.float32)
    source[0] = 0
    packed = encode(source, group=256, coarse_width=width)
    saved = {"payload": packed.payload, "maxima": packed.maxima}
    decoded = reference_codes(saved, source.shape, 256, width)
    for query in (width, 8):
        direct_codes, direct_scales = direct(source, 256, query)
        codes, scales = decoded[query]
        assert codes.tobytes() == direct_codes.tobytes()
        assert scales.tobytes() == direct_scales.tobytes()
    saved["payload"] = packed.payload.copy()
    saved["payload"][0, 0, 0] = 128
    with pytest.raises(ValueError, match="forbidden"):
        reference_codes(saved, source.shape, 256, width)
