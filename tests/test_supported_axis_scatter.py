from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from axis_scaled_scatter import AxisScaledScatter
from supported_axis_scatter import SupportedAxisScatter
from supported_inverse_work import SupportedInverseWork


@pytest.mark.parametrize("shared", [False, True])
def test_all_presence_patterns_match_dense_bits_and_symbolic_action_counts(shared):
    rng = np.random.default_rng(591)
    shape = dict(groups=2, windows=16, outputs=7)
    dense = AxisScaledScatter(**shape)
    sparse = SupportedAxisScatter(**shape)
    counts = SupportedInverseWork(16)
    alpha = np.full((16, 16), np.float32(0.01234567))
    beta = np.full((16, 7), np.float32(0.00271828))
    active = np.array(
        [[(pattern >> i) & 1 for pattern in range(16)] for i in range(4)], bool
    )
    support = np.broadcast_to(active[:, None], (4, 4, 16)).copy()
    flags = np.full((4, 16), shared)
    for g in range(2):
        for receiver in (dense, sparse):
            receiver.begin_group(
                g, alpha, beta, flags, support.reshape(16, 16), np.ones(16, bool)
            )
        counts.group(support, flags)
        for j in range(4):
            for i in range(4):
                for m in range(16):
                    value = rng.integers(-300000, 300001, 7).astype(np.float32)
                    value[0] = 0  # leading negation must not introduce -0
                    if not support[i, j, m]:
                        value.fill(0)
                    for receiver in (dense, sparse):
                        receiver.push(g, j, i, m, value)
    np.testing.assert_array_equal(
        dense.finish().view(np.uint32), sparse.finish().view(np.uint32)
    )
    actual, planned = sparse.report(), counts.report()
    assert actual["inverse_scalar_additions"] == planned["inverse_add_vectors"] * 7
    assert actual["leading_negation_vectors"] == planned["leading_negation_vectors"]
    assert actual["first_assignment_vectors"] == planned["first_assignment_vectors"]


def test_precombined_scale_has_actual_one_vector_scratch_and_fewer_multiplies():
    shape = dict(groups=1, windows=1, outputs=3)
    receivers = [SupportedAxisScatter(**shape, precombine=p) for p in (False, True)]
    steps = np.full((16, 1), np.float32(0.0123456))
    weights = np.full((16, 3), np.float32(0.0076543))
    for r in receivers:
        r.begin_group(
            0,
            steps,
            weights,
            np.ones((4, 1), bool),
            np.ones((16, 1), bool),
            np.ones(16, bool),
        )
    for j in range(4):
        for i in range(4):
            for r in receivers:
                r.push(
                    0, j, i, 0, np.array([i * 12347 + 17, j * 4577 - 43, 0], np.float32)
                )
    a, b = [r.report() for r in receivers]
    assert b["scale_temporary_bytes"] == 12
    assert b["reused_scale_vectors"] == 4
    assert (
        b["source_scale_scalar_multiplies"] + b["weight_scale_scalar_multiplies"] == 36
    )
    assert (
        a["source_scale_scalar_multiplies"] + a["weight_scale_scalar_multiplies"] == 48
    )
    assert np.linalg.norm(receivers[0].finish() - receivers[1].finish()) < 1e-3


def test_structural_zero_flags_cannot_hide_a_nonzero_dot():
    r = SupportedAxisScatter(groups=1, windows=1, outputs=1)
    r.begin_group(
        0,
        np.ones((16, 1), np.float32),
        np.ones((16, 1), np.float32),
        np.zeros((4, 1), bool),
        np.zeros((16, 1), bool),
        np.ones(16, bool),
    )
    with pytest.raises(ValueError):
        r.push(0, 0, 0, 0, np.ones(1, np.float32))


def test_underflow_is_not_claimed_inside_sequential_bitwise_proof():
    r = SupportedAxisScatter(groups=1, windows=1, outputs=1)
    r.begin_group(
        0,
        np.full((16, 1), np.float32(1e-30)),
        np.full((16, 1), np.float32(1e-30)),
        np.zeros((4, 1), bool),
        np.ones((16, 1), bool),
        np.ones(16, bool),
    )
    with pytest.raises(ValueError, match="underflow"):
        r.push(0, 0, 0, 0, np.ones(1, np.float32))


@pytest.mark.parametrize("step", [1e30, 1e-30])
def test_invalid_scale_product_falls_back_and_counts_failed_formation(step):
    r = SupportedAxisScatter(groups=1, windows=1, outputs=1, precombine=True)
    r.begin_group(
        0,
        np.full((16, 1), np.float32(step)),
        np.full((16, 1), np.float32(step)),
        np.ones((4, 1), bool),
        np.ones((16, 1), bool),
        np.ones(16, bool),
    )
    for j in range(4):
        for i in range(4):
            r.push(0, j, i, 0, np.zeros(1, np.float32))
    assert np.all(r.finish() == 0)
    assert r.report()["scale_exception_fallbacks"] == 4
    assert r.report()["source_scale_scalar_multiplies"] == 12
    assert r.report()["weight_scale_scalar_multiplies"] == 8
