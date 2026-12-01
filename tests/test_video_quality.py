"""Original reconstruction and temporal changes are different quantities."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from video_quality import quality


def test_original_psnr_and_temporal_axis_have_independent_manual_values():
    pixels = np.array([0, 255], dtype=np.uint8)[:, None, None, None].repeat(3, -1)
    native = np.full((1, 2, 1, 1, 3), .5)
    values = np.array([.25, .75])[None, :, None, None, None].repeat(3, -1)
    result = quality(values, pixels, native)
    assert math.isclose(result["vs_input"]["psnr_unit_range"], -10 * math.log10(.0625))
    assert result["vs_native"]["rmse"] == .25
    assert result["temporal_delta_vs_native"]["rmse"] == .5


def test_original_pixels_are_not_silently_treated_as_float_or_requantized():
    values = np.zeros((1, 2, 1, 1, 3))
    with pytest.raises(ValueError, match="uint8"):
        quality(values, values, values)
