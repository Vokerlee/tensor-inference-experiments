"""Equal implementation differences need not change reconstruction loss equally."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import reconstruction_metrics


def test_equal_size_changes_can_improve_or_worsen_the_native_reconstruction():
    rgb = np.zeros((2, 4, 5, 3), np.uint8)
    native = np.full(rgb.shape, 0.25, np.float32)
    better = reconstruction_metrics(np.full(rgb.shape, 0.125, np.float32), native, rgb)
    worse = reconstruction_metrics(np.full(rgb.shape, 0.375, np.float32), native, rgb)
    assert (
        better["implementation_difference_squared"]
        == worse["implementation_difference_squared"]
    )
    assert better["twice_error_inner_product"] < 0 < worse["twice_error_inner_product"]
    for row in (better, worse):
        assert (
            row["total_reconstruction_squared_error"]
            == row["native_reconstruction_squared_error"]
            + row["implementation_difference_squared"]
            + row["twice_error_inner_product"]
        )
        assert len(row["per_frame_image_vs_rgb"]) == 2
    assert (
        better["image_vs_rgb"]["psnr_unit_range"]
        > worse["image_vs_rgb"]["psnr_unit_range"]
    )


def test_rgb_geometry_storage_type_and_image_range_are_explicit():
    rgb = np.zeros((1, 2, 3, 3), np.uint8)
    value = np.zeros(rgb.shape, np.float32)
    for bad in (value + np.nan, value + 2, value.astype(np.float64), value[:, :1]):
        with pytest.raises(ValueError):
            reconstruction_metrics(bad, value, rgb)
