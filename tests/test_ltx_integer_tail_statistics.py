"""Independent tail enclosure, corruption and directed-group screen controls."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_integer_tail_statistics import encode
from bf16_quantizer_storage import decode as source_decode, encode as source_encode
from probe_ltx_integer_tail_statistics import audit_bounds, screen_bounds
from rms_norm_audit import exact_squared_norm


def test_native_cell_bound_and_corrupted_units_are_independently_checked():
    source = np.full((1, 256), np.float32(0.125))
    source[:, ::32] = 127
    compact = source_decode(source_encode(source))
    tail = (source - compact).reshape(1, 8, 32)
    exact = np.array([[exact_squared_norm(row) for row in tail[0]]], dtype=object)
    maximum = source_encode(source).maxima
    units = encode(source)
    cell_bound, group_bound = audit_bounds(units, maximum, exact)
    rows = screen_bounds(source, compact, exact, cell_bound, group_bound)
    assert all(
        r["integer_aligned_accepted"]
        <= r["decoded_cells_accepted"]
        <= r["reference_accepted"]
        for r in rows
    )
    damaged = units.copy()
    damaged[0, 0] = 0
    with pytest.raises(ValueError, match="underestimates"):
        audit_bounds(damaged, maximum, exact)
