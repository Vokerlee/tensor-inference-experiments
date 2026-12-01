"""Frame diagnostics use the temporal axis and distinct native/control errors."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_causal_sequence import frame_rows
from report_wan_temporal import video_images


def test_frame_axis_and_cache_control_are_distinct():
    native = np.zeros((1, 3, 5, 2, 2), dtype=np.float32)
    raw = native.copy()
    raw[:, :, 3] = 1 / 8
    actual = {"raw": raw, "images": video_images(raw)}
    control = {"raw": raw.copy(), "images": video_images(raw)}
    rows = frame_rows("example", "case", actual, native, control)
    assert [row["frame"] for row in rows] == list(range(5))
    assert [row["raw_rmse_vs_native"] for row in rows] == [0, 0, 0, 1 / 8, 0]
    assert all(row["image_bytes_equal_source9"] for row in rows)
    assert all(row["image_rmse_vs_source9"] == 0 for row in rows)
    with pytest.raises(ValueError):
        frame_rows("example", "case", actual, native[:, :, :4], control)
