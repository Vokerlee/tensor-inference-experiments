from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_bounded_ltx_endpoint import count_work, direct_codes
from endpoint_affine_refinement import prepare


@pytest.mark.parametrize("exponent", [-110, 0, 90])
def test_independent_queries_match_all_representation_fields(exponent):
    x = np.random.default_rng(42).normal(size=(4, 5, 256)).astype(np.float32)
    x[:, 0] = 0
    x[:, 1] = 200
    x[:, 1, :2] = 510
    x[:, 2] = -x[:, 1]
    x[:, 3] = 1
    x = np.ldexp(x, exponent)
    direct, produced = direct_codes(x), prepare(x, endpoint_provider="header")
    for field in ("low", "high", "centers", "steps", "formats"):
        np.testing.assert_array_equal(
            direct[field].view(np.uint8), getattr(produced, field).view(np.uint8)
        )
    np.testing.assert_array_equal(direct["full"], produced.full_codes())


def test_independent_service_counts_include_offset_and_high_together():
    x = np.zeros((4, 1, 256), np.float32)
    x[0] = 200
    x[0, 0, :2] = 510
    x[1] = -x[0]
    x[2, 0, 0] = 255
    direct = direct_codes(x)
    work = count_work(direct, 0, np.ones((256, 128), np.int8))
    assert work["matrix_low_vectors"] == 3
    assert work["offset_correction_vectors"] == 2
    assert work["coexisting_offset_high_vectors"] == 2
    assert work["maximum_sparse_coefficient"] == 2
    assert work["padded_vector_correction_steps"] == 5
    assert work["rhs_row_read_bytes"] == 640
    zero = count_work(direct, 0, np.zeros((256, 128), np.int8))
    assert not any(zero.values())
