from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from live_carry_state import encode


def test_independent_dense_oracle_rejects_a_mutated_delta():
    from probe_live_carry_state import verify

    high = np.zeros((2, 8), np.int8)
    high[:, :3] = [[1, -1, 1], [1, -1, 2]]
    formats = np.ones(2, np.uint8)
    encoded = encode(high, formats)
    verify(high, formats, encoded)
    changed = encoded.payload.copy()
    changed[-1] = 2
    with pytest.raises(AssertionError):
        verify(high, formats, replace(encoded, payload=changed))
