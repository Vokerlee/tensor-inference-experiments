"""Counterexamples distinguish shared-range zeros from unchanged precision."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_crossplane_scale_sharing import encode


def test_shared_range_can_zero_a_nonzero_plane_but_introduces_error():
    source = np.array([[[127.0, -127.0]], [[0.1, -0.1]]])
    independent = encode(source, 8, 128, 1)
    shared = encode(source, 8, 128, 2)
    assert independent["potential_zero_vectors"] == 0
    assert shared["potential_zero_vectors"] == 1
    assert shared["squared_source_error"] == pytest.approx(0.02)
    assert independent["squared_source_error"] == 0
    assert shared["logical_scale_values"] * 2 == independent["logical_scale_values"]
    assert shared["scale_barrier_source_values_per_row_kgroup"] == 256


def test_identical_planes_only_change_metadata_and_barrier():
    source = np.tile(np.array([[[0.0, 0.6, 127.0]]]), (4, 1, 1))
    independent = encode(source, 8, 256, 1)
    shared = encode(source, 8, 256, 4)
    assert independent["squared_source_error"] == shared["squared_source_error"]
    assert independent["potential_vectors"] == shared["potential_vectors"] == 4
    assert shared["logical_scale_values"] * 4 == independent["logical_scale_values"]


def test_zero_sources_and_invalid_domains():
    result = encode(np.zeros((4, 2, 130)), 6, 128, 4)
    assert result["squared_source_error"] == result["source_energy"] == 0
    assert result["potential_zero_vectors"] == result["potential_vectors"] == 16
    assert result["logical_scale_values"] == 4
    for source, plane_group in (
        (np.ones((4, 2, 130)), 3),
        (np.full((4, 2, 130), np.nan), 4),
    ):
        with pytest.raises(ValueError):
            encode(source, 8, 128, plane_group)
