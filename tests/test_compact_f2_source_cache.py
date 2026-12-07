from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import round_bf16
from common_k_precision import direct_frontend, encode
from compact_f2_source_cache import footprint, prepare


@pytest.mark.parametrize("channels", [256, 512])
def test_window_retention_and_compact_cache_preserve_current_codes_and_headers(
    channels,
):
    rng = np.random.default_rng(42)
    patches = round_bf16(
        np.ldexp(
            rng.normal(size=(2, channels, 6, 6)).astype(np.float32),
            rng.integers(-5, 6, size=(2, channels, 6, 6)),
        )
    )
    actual = prepare(patches, im2col_reserve_bytes=512 * 1024)
    source = direct_frontend(patches)
    for group, first in enumerate(range(0, channels, 256)):
        expected = encode(source[..., first : first + 256], mode="zero-point8")
        np.testing.assert_array_equal(
            actual.codes[..., first : first + 256].astype(np.int32), expected.codes
        )
        np.testing.assert_array_equal(
            actual.steps[group].view(np.uint32), expected.steps.view(np.uint32)
        )
        np.testing.assert_array_equal(actual.centers[group], expected.centers)
    assert actual.reservation["source_transform_fp32_additions"] == 32 * 8 * channels
    assert actual.codes.dtype == np.int8 and actual.reservation["capacity_fits"]


def test_capacity_includes_raw_source_weights_scratch_headers_and_im2col_reserve():
    layout = footprint((16, 512, 6, 6), im2col_reserve_bytes=512 * 1024)
    assert layout["capacity_fits"]
    assert layout["encoded_cache_logical_bytes"] == 16 * 64 * 512 + 2 * 16 * 64 * 6
    assert layout["argument_components"]["current_w8_bank"]["bytes"] == 32768
    assert (
        layout["argument_reserved_bytes"]
        > layout["encoded_cache_logical_bytes"] + 589824 + 512 * 1024
    )
    patches = np.zeros((16, 512, 6, 6), np.float32)
    with pytest.raises(ValueError, match="budget"):
        prepare(patches, im2col_reserve_bytes=2 * 1024**2)


def test_reject_non_bf16_source_instead_of_charging_half_its_storage():
    patches = np.full((1, 256, 6, 6), np.float32(1.001), np.float32)
    with pytest.raises(ValueError, match="BF16-exact"):
        prepare(patches, im2col_reserve_bytes=0)
