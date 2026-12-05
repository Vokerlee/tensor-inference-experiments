from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from exact_dyadic_packing import normalize_integer
from producer_exact_winograd import execute_codes, prepare_source
from producer_stripe_receiver import replay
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


def test_invalid_spatial_geometry_is_rejected():
    with pytest.raises(ValueError):
        replay(
            np.zeros((1, 128, 5, 5), np.float32), np.zeros((3, 128, 3, 3), np.float32)
        )
