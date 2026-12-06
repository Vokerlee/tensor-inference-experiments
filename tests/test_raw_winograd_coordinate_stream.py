from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import round_bf16
from raw_winograd_column_cache import coordinate_rows
from raw_winograd_frontends import encode_source, transform


@pytest.mark.parametrize("channels", [1, 7, 256, 257])
@pytest.mark.parametrize("reciprocal", [False, True])
def test_coordinate_stream_matches_full_transform_and_reuses_one_row_buffer(
    channels, reciprocal
):
    rng = np.random.default_rng(channels)
    patches = round_bf16(rng.normal(size=(1, channels, 6, 6)).astype(np.float32))
    original = patches.view(np.uint32).copy()
    full = transform(patches, "fp32-direct").values.reshape(4, 4, 4, channels)
    windows = np.concatenate(
        [patches[:, :, y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
    )
    for start in range(0, channels, 256):
        k = min(256, channels - start)
        for i in range(4):
            for j in range(4):
                expected, _ = encode_source(
                    full[i, j, :, start : start + 256], reciprocal=reciprocal
                )
                previous = None
                for row in coordinate_rows(
                    windows[:, start : start + 256], i, j, reciprocal=reciprocal
                ):
                    np.testing.assert_array_equal(row.codes, expected.codes[row.window])
                    assert row.step.view(np.uint32) == expected.steps[row.window].view(
                        np.uint32
                    )
                    assert row.transform_scratch_bytes == 8 * k <= 2048
                    assert row.code_buffer_bytes == k <= 256
                    assert not row.codes.flags.writeable
                    if previous is not None:
                        assert np.shares_memory(previous, row.codes)
                    previous = row.codes
    np.testing.assert_array_equal(patches.view(np.uint32), original)


def test_coordinate_stream_zero_rows_and_index_contract():
    windows = np.full((2, 7, 4, 8), np.float32(-0.0))[:, :, :, ::2]
    for i in range(4):
        for j in range(4):
            rows = coordinate_rows(windows, i, j)
            for row in rows:
                assert not row.codes.any() and row.step == 1
    with pytest.raises(ValueError):
        next(coordinate_rows(windows, 4, 0))
    with pytest.raises(ValueError):
        next(coordinate_rows(windows, 0, True))
