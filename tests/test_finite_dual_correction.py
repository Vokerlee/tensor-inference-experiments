"""Contract anchors; all numerical execution belongs on the hosted route."""

from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from finite_dual_correction import correct, epilogue
from native_scalar_gate import UnsupportedArithmetic, constant, gamma


def one():
    return dict(alpha=np.array([1], dtype=np.float32), beta=np.array([1], dtype=np.float32),
                merge_gamma=constant(gamma(1), True), norm_upper=np.float32(1),
                b_l1_upper=np.float32(1), b_inf_upper=np.float32(1))


def test_signed_actions_and_zero_bit_identity():
    for sign in (-1, 1):
        output = np.array([2], dtype=np.float32)
        served, r = correct(np.array([sign], dtype=np.float32), output, np.array([1], dtype=np.float32),
                            np.array([0], dtype=np.float32), np.array([1], dtype=np.float32), output, one())
        assert r["status"] == "served" and sign * r["coefficient"] > 0
        assert abs(F(float(served[0])) - (2 - sign)) < 1
    minus_zero = np.array([-0.], dtype=np.float32)
    served, r = correct(np.array([0], dtype=np.float32), minus_zero, np.array([1], dtype=np.float32),
                        np.array([0], dtype=np.float32), np.array([1], dtype=np.float32), minus_zero, one())
    assert r["status"] == "backend_zero"
    assert served.tobytes() == minus_zero.tobytes()


def test_large_orthogonal_candidate_can_reject_epilogue():
    error, q, g = (np.zeros(257, dtype=np.float32) for _ in range(3))
    error[-1], g[-1], q[0] = 1, 2, 2. ** 100
    b = np.array([1, -1], dtype=np.float32)
    metadata = dict(alpha=np.array([0, 2], dtype=np.float32), beta=np.array([2, 2], dtype=np.float32),
                    merge_gamma=constant(gamma(2), True), norm_upper=np.float32(2),
                    b_l1_upper=np.float32(2), b_inf_upper=np.float32(1))
    output = np.full(2, 2. ** 100, dtype=np.float32)
    # The conservative scalar bound itself can overflow here: rejecting an
    # unsupported range is also necessary, rather than silently certifying it.
    with pytest.raises(UnsupportedArithmetic):
        correct(error, q, g, np.zeros(2, dtype=np.float32), b, output, metadata)
    q[0] = 2. ** 40
    output[:] = 2. ** 40
    served, record = correct(error, q, g, np.zeros(2, dtype=np.float32), b, output, metadata)
    assert record["status"] == "epilogue_rejected"
    assert served.tobytes() == output.tobytes()


def test_two_rounds_and_product_underflow():
    z = np.array([1], dtype=np.float32)
    b = np.array([1 + 2. ** -23], dtype=np.float32)
    c = np.float32(1 - 2. ** -23)
    assert epilogue(z, b, c)[0] == 0
    assert F(float(z[0])) - F(float(b[0])) * F(float(c)) != 0
    with pytest.raises(UnsupportedArithmetic):
        epilogue(z, np.array([2. ** -100], dtype=np.float32), np.float32(2. ** -100))
