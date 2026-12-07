from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_shared_refinement import prepare
from endpoint_affine_refinement import prepare as endpoint
from shared_query_carrier import Carrier, pack


def test_all_ternary_lanes_survive_byte_crossings_and_exact_pack_size():
    coarse = np.tile(np.arange(-128, 128, dtype=np.int16), (3, 1)).astype(np.int8)
    coarse = coarse[None]
    centers = np.zeros((1, 3), np.int16)
    residual = np.array([-1, 0, 1], np.int32)[None, :, None]
    fine = 2 * coarse.astype(np.int32) + residual
    stored = pack(coarse, fine, centers)
    assert stored.payload_bytes == 3 * 320
    assert stored.pending_zero_point_bytes == 3
    actual_coarse, actual_fine = stored.queries()
    np.testing.assert_array_equal(actual_coarse, coarse)
    np.testing.assert_array_equal(actual_fine, fine)


@pytest.mark.parametrize("kind", ["ties", "random", "zero", "constant", "negative"])
def test_source_queries_and_pending_coarse_header(kind):
    rng = np.random.default_rng(59)
    if kind == "ties":
        values = np.linspace(-127.5, 127.5, 256, dtype=np.float32)
    elif kind == "random":
        values = rng.normal(3, 2, (5, 256)).astype(np.float32)
    elif kind == "zero":
        values = np.zeros(256, np.float32)
    elif kind == "constant":
        values = np.full(256, 200, np.float32)
    else:
        values = -np.full(256, 200, np.float32)
        values[:2] = -510
    values = values.reshape(1, -1, 256)
    source = prepare(values)
    stored = pack(source.coarse.codes, source.fine.codes, source.coarse.centers)
    coarse, fine = stored.queries()
    np.testing.assert_array_equal(coarse, source.coarse.codes)
    np.testing.assert_array_equal(fine, source.fine.codes)
    selected = endpoint(values, endpoint_provider="header")
    if kind == "constant":
        assert np.any(selected.centers != source.coarse.centers)
    # Mutating a final selected center cannot alter the independent pending z.
    np.testing.assert_array_equal(
        128 - stored.coarse_zero_points.astype(np.int16), source.coarse.centers
    )


def test_reserved_code_and_nonternary_input_are_rejected():
    coarse = np.zeros((1, 1, 8), np.int8)
    fine = np.zeros((1, 1, 8), np.int32)
    center = np.zeros((1, 1), np.int16)
    stored = pack(coarse, fine, center)
    changed = stored.payload.copy()
    changed[..., 1] |= 3
    with pytest.raises(ValueError, match="reserved"):
        Carrier(changed, stored.coarse_zero_points).queries()
    fine[..., 0] = 2
    with pytest.raises(ValueError, match="ternary"):
        pack(coarse, fine, center)


@pytest.mark.parametrize("exponent", [-120, -80, -10, 0, 40, 100, 120])
def test_queries_across_normal_scale_exponents_match_direct_arithmetic(exponent):
    from audit_bounded_ltx_refinement import direct_sources

    row = np.linspace(-250, 255, 256, dtype=np.float32)
    values = np.ldexp(row, exponent).reshape(1, 1, 256)
    prepared = prepare(values)
    coarse, step, center = direct_sources(values)["zero-point8"]
    fine = np.rint(np.float32(2) * (values / step[..., None])).astype(np.int32)
    stored = pack(prepared.coarse.codes, prepared.fine.codes, prepared.coarse.centers)
    b, q = stored.queries()
    np.testing.assert_array_equal(b, coarse)
    np.testing.assert_array_equal(q, fine)
    np.testing.assert_array_equal(
        128 - stored.coarse_zero_points.astype(np.int16), center
    )
