from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from exact_dyadic_packing import normalize_integer
from producer_exact_winograd import execute_codes, prepare_source
from producer_stripe_receiver import replay
from producer_stripe_receiver_audit import reference
from winograd_precision_control import coefficients


@pytest.mark.parametrize("zeros", [False, True])
def test_current_digit_receiver_replays_parent_with_k_and_n_tails(zeros):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1, 257, 6, 6)).astype(np.float32)
    if zeros:
        x[:] = 0
    w = rng.normal(size=(129, 257, 3, 3)).astype(np.float32)
    bias = rng.normal(size=129).astype(np.float32)
    full = prepare_source(x)
    refs = np.broadcast_to(full.exponents[None], (16, *full.exponents.shape))
    codes, exponents, _ = normalize_integer(full.codes, refs)
    _, kernel = coefficients(full.grid.reconstructed().numpy(), w)
    expected, groups = execute_codes(codes, exponents, kernel, bias)
    result = replay(
        x,
        w,
        bias,
        reference_case=dict(groups=groups, output_identity=array_identity(expected)),
    )
    np.testing.assert_array_equal(result.outputs["retained-late"], expected)
    assert len(result.partials) == 16 * 2 * 2
    assert len(result.stripes) == 4
    if not zeros:
        assert any(not row["float_supported"] for row in result.stripes)
    for value in result.outputs.values():
        np.testing.assert_allclose(value, expected, rtol=2e-5, atol=2e-4)
    independent, partials, stripes, work = reference(x, w, bias)
    for key in result.outputs:
        np.testing.assert_array_equal(result.outputs[key], independent[key])
    assert result.work == work
    key = lambda row: (row["plane"], row["channel_start"], row["output_start"])
    old = {key(row): row for row in result.partials}
    for p in partials:
        assert all(old[key(p)][field] == value for field, value in p.items())
    for native, checked in zip(result.stripes, stripes):
        assert all(native[field] == value for field, value in checked.items())


def test_invalid_spatial_geometry_is_rejected():
    with pytest.raises(ValueError):
        replay(
            np.zeros((1, 128, 5, 5), np.float32), np.zeros((3, 128, 3, 3), np.float32)
        )
