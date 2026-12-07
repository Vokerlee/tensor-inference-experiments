from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_f2_source_provider import CurrentSource, footprint
from array_evidence_audit import round_bf16
from compact_f2_source_cache import prepare


def contexts(groups, inverse):
    if inverse == "early":
        return [(r, c, g) for g in range(groups) for c in range(4) for r in range(4)]
    return [(r, c, g) for c in range(4) for r in range(4) for g in range(groups)]


@pytest.mark.parametrize("mode", ["direct", "column"])
@pytest.mark.parametrize("inverse", ["early", "late"])
@pytest.mark.parametrize("groups", [1, 2])
def test_exact_codes_headers_and_charged_lifetimes(mode, inverse, groups):
    rng = np.random.default_rng(42)
    patches = round_bf16(rng.normal(size=(1, 256 * groups, 6, 6)).astype(np.float32))
    expected = prepare(patches, im2col_reserve_bytes=0)
    actual = CurrentSource(
        patches, mode=mode, inverse=inverse, panels=2, im2col_reserve_bytes=0
    )
    for _ in range(2):
        for r, c, g in contexts(groups, inverse):
            get = actual.context(r, c, g)
            for u in range(4):
                q, scale, center = get(u)
                np.testing.assert_array_equal(
                    q, expected.codes[4 * r + c, u, 256 * g : 256 * (g + 1)]
                )
                assert scale.view(np.uint32) == expected.steps[g, 4 * r + c, u].view(
                    np.uint32
                )
                assert center == expected.centers[g, 4 * r + c, u]
                assert not q.flags.writeable
    result = actual.finish()
    count = 4 * 256 * groups * 2
    assert (
        result["source_transform_fp32_additions"]
        == (48 if mode == "direct" else 32) * count
    )
    assert result["source_values_read"] == (64 if mode == "direct" else 32) * count
    assert (
        result["source_range_values"] == result["source_division_values"] == 16 * count
    )
    assert result["range_rows"] == result["rows"] == 16 * 4 * groups * 2
    if mode == "column":
        retained = 4 * 4 * (groups if inverse == "late" else 1) * 262
        assert result["retained_cache_bytes"] == retained
        assert (
            result["source_cache_write_bytes"]
            == result["source_cache_read_bytes"]
            == 16 * 4 * groups * 2 * 262
        )
    else:
        assert (
            result["retained_cache_bytes"]
            == result["source_cache_write_bytes"]
            == result["source_cache_read_bytes"]
            == 0
        )
    with pytest.raises(ValueError):
        actual.finish()


def test_capacity_and_missing_source_are_rejected():
    patches = np.zeros((1, 512, 6, 6), np.float32)
    with pytest.raises(ValueError, match="budget"):
        CurrentSource(
            patches,
            mode="direct",
            inverse="late",
            panels=1,
            im2col_reserve_bytes=2 * 1024**2,
        )
    source = CurrentSource(
        patches, mode="column", inverse="late", panels=1, im2col_reserve_bytes=0
    )
    with pytest.raises(ValueError, match="order"):
        source.context(0, 0, 1)
    get = source.context(0, 0, 0)
    get(0)
    with pytest.raises(ValueError, match="drain"):
        source.context(0, 0, 1)
    with pytest.raises(ValueError, match="order"):
        get(2)
    with pytest.raises(ValueError, match="complete"):
        source.finish()


def test_late_column_charges_all_groups_and_non_bf16_is_rejected():
    early = footprint(
        (16, 512, 6, 6), mode="column", inverse="early", im2col_reserve_bytes=524288
    )
    late = footprint(
        (16, 512, 6, 6), mode="column", inverse="late", im2col_reserve_bytes=524288
    )
    assert early["encoded_cache_logical_bytes"] == 67072
    assert late["encoded_cache_logical_bytes"] == 134144
    assert late["argument_reserved_bytes"] - early["argument_reserved_bytes"] == 67072
    with pytest.raises(ValueError, match="BF16-exact"):
        CurrentSource(
            np.full((1, 256, 6, 6), 1.001, np.float32),
            mode="direct",
            inverse="late",
            panels=1,
            im2col_reserve_bytes=0,
        )
