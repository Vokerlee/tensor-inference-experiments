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


def historical_vertical_frontend(patches):
    b = np.array(
        [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.float32
    )
    tiles = np.concatenate(
        [patches[:, :, y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
    )
    values = b @ tiles @ b.T
    return values.transpose(2, 3, 0, 1).reshape(16, len(tiles), patches.shape[1])


@pytest.mark.parametrize("channels", [256, 512])
def test_persistent_low_high_cache_preserves_original_selector(channels):
    rng = np.random.default_rng(42)
    patches = round_bf16(rng.normal(size=(1, channels, 6, 6)).astype(np.float32))
    patches[0, 0, 1, 1] = 60
    cache = prepare(patches, im2col_reserve_bytes=0)
    values = historical_vertical_frontend(patches)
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


def test_axis_order_changes_a_live_precision_decision_on_bf16_exact_data():
    patches = np.zeros((1, 256, 6, 6), np.float32)
    patches[0, 0, 0, 0] = 2**24
    patches[0, 0, 0, 2] = -1
    patches[0, 0, 2, 0] = 2**24
    horizontal = direct_frontend(patches)
    vertical = historical_vertical_frontend(patches)
    assert horizontal[0, 0, 0] == 0 and vertical[0, 0, 0] == 1
    changed = select(
        horizontal,
        coarse_encode(horizontal, mode="zero-point8"),
        encode(horizontal, 9),
        threshold=4,
        gain=1.0,
    )
    original = select(
        vertical,
        coarse_encode(vertical, mode="zero-point8"),
        encode(vertical, 9),
        threshold=4,
        gain=1.0,
    )
    assert not changed.refined[0, 0] and original.refined[0, 0]
    cache = prepare(patches, im2col_reserve_bytes=0)
    scratch = np.empty(256, np.int32)
    step, center = cache.decode(0, 0, 0, scratch)
    np.testing.assert_array_equal(scratch, original.codes[0, 0])
    assert step.view(np.uint32) == original.steps[0, 0].view(np.uint32)
    assert center == original.centers[0, 0]


def test_worst_case_sparse_capacity_and_invalid_source():
    r = footprint((16, 512, 6, 6), im2col_reserve_bytes=524288)
    assert r["argument_reserved_bytes"] == 1772288
    assert r["encoded_cache_logical_bytes"] == 555008
    with pytest.raises(ValueError, match="budget"):
        prepare(np.zeros((1, 256, 6, 6), np.float32), im2col_reserve_bytes=2 * 1024**2)
    with pytest.raises(ValueError, match="BF16-exact"):
        prepare(np.full((1, 256, 6, 6), 1.001, np.float32), im2col_reserve_bytes=0)
