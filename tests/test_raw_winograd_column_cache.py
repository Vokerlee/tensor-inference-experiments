from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import round_bf16
from raw_winograd_frontends import encode_source, transform
from raw_winograd_column_cache import prepare_column


@pytest.mark.parametrize("channels", [1, 7, 256, 257])
@pytest.mark.parametrize("reciprocal", [False, True])
def test_alias_safe_scratch_matches_materialized_horizontal_transform(
    channels, reciprocal
):
    rng = np.random.default_rng(channels)
    patches = round_bf16(rng.normal(size=(2, channels, 6, 6)).astype(np.float32))
    before = patches.view(np.uint32).copy()
    full = transform(patches, "fp32-horizontal").values.reshape(4, 4, 8, channels)
    windows = np.concatenate(
        [patches[:, :, y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
    )
    for start in range(0, channels, 256):
        for column in range(4):
            actual = prepare_column(
                windows[:, start : start + 256], column, reciprocal=reciprocal
            )
            expected, _ = encode_source(
                full[:, column, :, start : start + 256], reciprocal=reciprocal
            )
            np.testing.assert_array_equal(actual.codes, expected.codes)
            np.testing.assert_array_equal(
                actual.steps.view(np.uint32), expected.steps.view(np.uint32)
            )
            live = min(256, channels - start)
            assert actual.workspace_bytes == 4 * live * 4 <= 4096
            assert actual.counters["code_bytes"] == 4 * 8 * live
            assert actual.counters["scale_bytes"] == 4 * 8 * 4
            assert actual.counters["source_transform_scalar_additions"] == 8 * 8 * live
    np.testing.assert_array_equal(patches.view(np.uint32), before)


def test_zero_rows_signed_zero_strides_and_invalid_inputs():
    windows = np.full((2, 7, 4, 8), np.float32(-0.0))[:, :, :, ::2]
    assert not windows.flags.c_contiguous
    for column in range(4):
        actual = prepare_column(windows, column)
        assert not actual.codes.any()
        np.testing.assert_array_equal(actual.steps, np.ones((4, 2), np.float32))
    for bad in (-1, 4, True):
        with pytest.raises(ValueError):
            prepare_column(windows, bad)
    windows[0, 0, 0, 0] = np.nextafter(np.float32(1), np.float32(2))
    with pytest.raises(ValueError):
        prepare_column(windows, 0)
