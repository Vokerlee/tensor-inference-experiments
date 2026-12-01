"""Prefix checks reject both leakage and vacuous interventions."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from video_prefix import compare


def test_same_shape_prefix_is_unchanged_but_future_suffix_really_changes():
    original = np.zeros((1, 3, 9, 2, 2), dtype=np.float32)
    changed = original.copy()
    changed[:, :, 5:] = 1
    result = compare(original, changed, 5)
    assert result["prefix_bit_identical"] and result["changed_suffix_scalars"] == 48
    changed[:, :, 4] = 1
    with pytest.raises(ValueError, match="unchanged prefix"):
        compare(original, changed, 5)
    with pytest.raises(ValueError, match="changed suffix"):
        compare(original, original, 5)
