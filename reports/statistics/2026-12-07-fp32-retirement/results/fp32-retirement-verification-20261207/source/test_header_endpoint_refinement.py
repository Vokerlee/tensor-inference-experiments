from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_shared_refinement import prepare as shared_prepare
from endpoint_affine_refinement import header_endpoints, prepare
from probe_endpoint_affine_refinement import verify_direct


@pytest.mark.parametrize("exponent", [-110, -30, 0, 90])
def test_current_headers_preserve_endpoint_and_selected_words(exponent):
    rng = np.random.default_rng(20261207)
    x = rng.normal(size=(2, 19, 256)).astype(np.float32)
    x[:, 0] = 0
    x[:, 1] = 200
    x[:, 1, :2] = 510
    x[:, 2] = -x[:, 1]
    x[:, 3] = 17
    x[:, 4] = -17
    x = np.ldexp(x, exponent)
    shared = shared_prepare(x)
    lo, hi = header_endpoints(shared)
    np.testing.assert_array_equal(lo, np.minimum(shared.fine.codes.min(-1), 0))
    np.testing.assert_array_equal(hi, np.maximum(shared.fine.codes.max(-1), 0))
    reduced, header = prepare(x), prepare(x, endpoint_provider="header")
    for field in ("low", "high", "centers", "steps", "formats", "refined"):
        a, b = getattr(reduced, field), getattr(header, field)
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))
    verify_direct(x, header)
    assert (
        header.statistics["additional_header_fp32_divisions"]
        == shared.coarse.steps.size
    )
    assert header.statistics["proposed_additional_carrier_read_bytes"] == 0
    assert header.statistics["endpoint_reduction_integer_comparisons"] == 0
    assert header.statistics["endpoint_tail_comparisons"] == 2 * x.size


def test_ties_and_adjacent_fp32_values_use_same_division_queries():
    values = np.array([0, 0.25, 0.75, 1.25, 1.75, 2.25, -2.25, 127.5], np.float32)
    x = np.tile(values, (1, 5, 1))
    x[0, 1] = np.nextafter(x[0, 1], np.float32(np.inf))
    x[0, 2] = np.nextafter(x[0, 2], np.float32(-np.inf))
    x[0, 3] *= np.float32(-1)
    x[0, 4] = -np.float32(0)
    header = prepare(x, endpoint_provider="header")
    verify_direct(x, header)
    np.testing.assert_array_equal(header.full_codes(), prepare(x).full_codes())


def test_subnormal_half_step_keeps_existing_guard():
    x = np.zeros((1, 1, 8), np.float32)
    x[0, 0, 0] = np.finfo(np.float32).tiny * 255
    with pytest.raises(ValueError, match="coarse fallback"):
        prepare(x, endpoint_provider="header")
