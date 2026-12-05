"""Independent spectrum replay and rejection of altered decisions/counts."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_winograd_tile_basis_screen import check_operator
from winograd_tile_basis_screen import screen


@pytest.mark.parametrize("damage", [None, "spectrum", "output", "mode", "count"])
def test_matrix_auditor_and_corruption_checks(damage):
    rng = np.random.default_rng(42)
    source = rng.integers(-4, 5, size=(3, 272, 6, 6)).astype(np.float64)
    reference = rng.integers(-8, 9, size=(3, 5, 4, 4)).astype(np.float64)
    rows, saved = screen(source, [4, 8], reference)
    if damage == "spectrum":
        saved["row_energy"][0, 1] += 1
    elif damage == "output":
        saved["output_row_energy"][0, 1] += 1
    elif damage == "mode":
        saved["selected_mask"][0, 0] ^= 1
    elif damage == "count":
        rows[0]["basis_nonzero_k256_vectors_after_omission"] += 1
    if damage:
        with pytest.raises(AssertionError):
            check_operator(dict(rows=rows), saved, source, reference, [4, 8])
    else:
        assert check_operator(dict(rows=rows), saved, source, reference, [4, 8]) == 4
