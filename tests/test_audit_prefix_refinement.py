from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_prefix_refinement import prefix_oracle


def test_independent_full_code_oracle_handles_exact_boundary_and_zero_bypass():
    q = np.zeros((1, 4, 256), np.int32)
    q[0, 0, :9] = 255
    q[0, 1, :8] = 255
    q[0, 1, 128] = 255
    q[0, 2, 255] = -255
    active = np.any(q != 0, axis=-1)
    chosen, visits, seen, counts = prefix_oracle(q, active, 8, 128)
    np.testing.assert_array_equal(chosen, [[False, False, True, False]])
    np.testing.assert_array_equal(visits, [[128, 256, 256, 0]])
    np.testing.assert_array_equal(seen, [[9, 9, 1, 0]])
    assert counts["coarse_encoder_values"] == 512
    assert counts["avoided_fine_encoder_values"] == 128
    chosen, visits, seen, counts = prefix_oracle(q, active, 0, 128)
    assert not chosen.any() and not visits.any() and not seen.any()
    assert counts["fine_chunks"] == 0 and counts["coarse_chunks"] == 6
