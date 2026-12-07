from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quarter_lattice_source import encode, round_shift


@pytest.mark.parametrize("direction", [-np.inf, 0, np.inf])
def test_affine_domain_preserves_both_queries_at_all_quarter_boundaries(direction):
    cuts = np.arange(-255, 255.25, 0.25, dtype=np.float32)
    values = cuts if direction == 0 else np.nextafter(cuts, np.float32(direction))
    values = values[np.abs(values) <= 255][None, :, None]
    carrier = encode(values, np.full(values.shape[:-1], -1, np.int16), maximum=510)
    assert np.abs(carrier.astype(np.int32)).max() <= 2040
    for shift, gain in ((3, 1), (2, 2)):
        np.testing.assert_array_equal(
            round_shift(carrier, shift, maximum=510),
            np.rint(values * np.float32(gain)).astype(np.int32),
        )


def test_new_domain_is_explicit_and_does_not_silently_extend_old_limits():
    values = np.array([[[255]]], np.float32)
    exponent = np.array([[-1]], np.int16)
    with pytest.raises(ValueError):
        encode(values, exponent, maximum=254)
    with pytest.raises(ValueError):
        round_shift(np.array([2040], np.int16), 3, maximum=254)
    with pytest.raises(ValueError):
        encode(np.nextafter(values, np.float32(np.inf)), exponent, maximum=510)
