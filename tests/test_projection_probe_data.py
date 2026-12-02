"""POT boundaries, signed/zero values, physical tails and container integrity."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from projection_probe_data import arrays, fixed_weight, pot_steps, source_grid


def test_exact_power_boundaries_and_tail_zero_groups():
    values = np.array([[127.0, np.nextafter(127.0, np.inf)], [0.0, 0.0]])
    scale, active = pot_steps(values, axis=0)
    np.testing.assert_array_equal(scale, [1.0, 2.0])
    assert active.all()
    source = np.array([[1.0, -2.0, 0.0], [0.0, 0.0, -127.0]])
    scale, active, expanded = source_grid(source, group=2)
    assert scale.shape == active.shape == (2, 2)
    assert expanded.shape == source.shape
    np.testing.assert_array_equal(active, [[True, False], [False, True]])
    assert np.all(np.abs(source) <= expanded * 127)


def test_fixed_weight_tail_is_a_contained_exact_integer_grid():
    values = np.arange(-12, 13).reshape(5, 5).astype(np.float64) / 8
    reconstructed, exponents = fixed_weight(values, group=3, panel=2)
    assert reconstructed.shape == values.shape and exponents.shape == (2, 3)
    np.testing.assert_array_equal(reconstructed, values)


def test_container_integrity_and_escape_checks(tmp_path):
    np.savez_compressed(tmp_path / "values.npz", source=np.arange(4))
    record = {"arrays": "values.npz", "arrays_sha256": digest(tmp_path / "values.npz")}
    np.testing.assert_array_equal(arrays(tmp_path, record)["source"], np.arange(4))
    with pytest.raises(ValueError):
        arrays(tmp_path, dict(record, arrays="../values.npz"))
    with pytest.raises(ValueError):
        arrays(tmp_path, dict(record, arrays_sha256="0" * 64))
    with pytest.raises(ValueError):
        pot_steps(np.array([np.nan]), axis=None)
