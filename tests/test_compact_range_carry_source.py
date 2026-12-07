from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import round_bf16
from common_k_precision import direct_frontend
from compact_range_carry_source import footprint, prepare
from post_affine_control import encode as coarse_encode
from range_carry_precision import select
from winograd_precision_control import encode


@pytest.mark.parametrize("channels", [256, 512])
def test_persistent_low_high_cache_preserves_original_selector(channels):
    rng = np.random.default_rng(42)
    patches = round_bf16(rng.normal(size=(1, channels, 6, 6)).astype(np.float32))
    patches[0, 0, 1, 1] = 60
    cache = prepare(patches, im2col_reserve_bytes=0)
    values = direct_frontend(patches)
    scratch = np.empty(256, np.int32)
    for group, first in enumerate(range(0, channels, 256)):
        x = values[:, :, first : first + 256]
        expected = select(
            x, coarse_encode(x, mode="zero-point8"), encode(x, 9), threshold=4, gain=1.0
        )
        for p in range(16):
            for u in range(4):
                step, center = cache.decode(p, u, group, scratch)
                np.testing.assert_array_equal(scratch, expected.codes[p, u])
                assert step.view(np.uint32) == expected.steps[p, u].view(np.uint32)
                assert center == expected.centers[p, u]
        np.testing.assert_array_equal(cache.counts[group] > 0, expected.refined)
        assert cache.selection[group] == expected.statistics
    assert cache.low.dtype == np.int8 and not cache.low.flags.writeable
    assert cache.retained_bytes == cache.reservation["encoded_cache_logical_bytes"]
    assert "torch" not in sys.modules


def test_worst_case_sparse_capacity_and_invalid_source():
    r = footprint((16, 512, 6, 6), im2col_reserve_bytes=524288)
    assert r["argument_reserved_bytes"] == 1772288
    assert r["encoded_cache_logical_bytes"] == 555008
    with pytest.raises(ValueError, match="budget"):
        prepare(np.zeros((1, 256, 6, 6), np.float32), im2col_reserve_bytes=2 * 1024**2)
    with pytest.raises(ValueError, match="BF16-exact"):
        prepare(np.full((1, 256, 6, 6), 1.001, np.float32), im2col_reserve_bytes=0)
