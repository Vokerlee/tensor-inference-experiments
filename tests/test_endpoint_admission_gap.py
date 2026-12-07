"""A BF16 witness: endpoint-only fine admission is not a completeness test.

This does not propose a new recentering identity. Earlier centered-carry
experiments held an S8 mask fixed; here the missed condition is ADMISSION.
A middle interval can cover a dense cluster while both endpoint windows fail.
Any implementation must separately pay its counter, center and sparse work.
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_shared_refinement import prepare as shared_prepare
from endpoint_affine_refinement import header_endpoints, prepare


def test_endpoint_rejection_can_miss_a_degree_two_exact_fine_encoding():
    values = np.array([0] + [251] * 127 + [260] * 127 + [510], np.float32).reshape(
        1, 1, 256
    )
    # Every supplied activation is exactly BF16-representable.
    assert np.all((values.view(np.uint32) & 0xFFFF) == 0)
    selected = prepare(values, endpoint_provider="header")
    assert not selected.refined.any()
    current = selected.full_codes().astype(np.float32) * selected.steps[..., None]
    assert np.square(values - current).sum(dtype=np.float64) == 127
    prepared = shared_prepare(values)
    lower, upper = header_endpoints(prepared)
    center = (lower + upper) // 2
    fine = prepared.fine.codes.astype(np.int32)
    high = (fine - center[..., None] + 128) // 256
    low = fine - center[..., None] - 256 * high
    assert center.item() == 255
    assert np.count_nonzero(high) == 2
    assert low.min() >= -128 and low.max() <= 127
    assert np.abs(high).max() == 1
    integer = low + 256 * high + center[..., None]
    np.testing.assert_array_equal(integer, fine)
    decoded = integer.astype(np.float32) * prepared.fine.steps[..., None]
    np.testing.assert_array_equal(decoded.view(np.uint32), values.view(np.uint32))
