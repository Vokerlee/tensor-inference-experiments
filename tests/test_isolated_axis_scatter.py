from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from isolated_axis_scatter import IsolatedAxisScatter

INVERSE = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.float64)


def expected_work(active, mode, isolated, layout):
    """Independent symbolic counts, with one spatial first assignment per role."""
    multiplications = vertical = horizontal = 0
    spatial_terms = np.zeros((2, 2), int)
    for group in range(len(active)):
        for j in range(4):
            present = active[group, j::4]
            roles = (INVERSE != 0) & present
            live = roles.any(1)
            if mode != 2:
                vertical += np.maximum(roles.sum(1) - 1, 0).sum()
                multiplications += (
                    2 * present.sum()
                    if mode == 0
                    else (3 if live.sum() == 2 else 2 * live.sum())
                )
                terms = live.astype(int)
            else:
                other = roles.copy()
                other[:, isolated] = False
                remaining = other.any(1)
                isolated_roles = roles[:, isolated]
                vertical += np.maximum(other.sum(1) - 1, 0).sum()
                if layout == "vertical":
                    vertical += (remaining & isolated_roles).sum()
                    multiplications += remaining.sum() + present[isolated] + live.sum()
                    terms = live.astype(int)
                else:
                    multiplications += 2 * present[isolated] + (
                        3 if remaining.sum() == 2 else 2 * remaining.sum()
                    )
                    terms = remaining.astype(int) + isolated_roles
            for x in range(2):
                if INVERSE[x, j]:
                    spatial_terms[:, x] += terms
    horizontal = np.maximum(spatial_terms - 1, 0).sum()
    return int(multiplications), int(vertical), int(horizontal)


@pytest.mark.parametrize("isolated", range(4))
@pytest.mark.parametrize("mask", range(16))
def test_stream_matches_real_arithmetic_and_independent_support_work(isolated, mask):
    groups, outputs = 2, 5
    rng = np.random.default_rng(16 * isolated + mask)
    products = rng.integers(-10000, 10001, (groups, 16, outputs)).astype(np.float32)
    active = (
        np.tile([(mask >> i) & 1 for i in range(4)], (groups, 4, 1))
        .swapaxes(1, 2)
        .reshape(groups, 16)
        .astype(bool)
    )
    products[~active] = 0
    for mode in range(3):
        steps = rng.uniform(0.01, 0.1, (groups, 16, 1)).astype(np.float32)
        weights = rng.uniform(0.01, 0.1, (groups, 4, outputs)).astype(np.float32)
        if mode:
            for j in range(4):
                shared = [i for i in range(4) if mode == 1 or i != isolated]
                for i in shared:
                    steps[:, 4 * i + j] = steps[:, 4 * shared[0] + j]
        expected = np.zeros((outputs, 2, 2), np.float64)
        for g in range(groups):
            scaled = (
                products[g].astype(np.float64) * steps[g] * np.tile(weights[g], (4, 1))
            )
            for n in range(outputs):
                expected[n] += INVERSE @ scaled[:, n].reshape(4, 4) @ INVERSE.T
        for layout in ("spatial", "vertical"):
            receiver = IsolatedAxisScatter(
                groups=groups, windows=1, outputs=outputs, layout=layout
            )
            for g in range(groups):
                receiver.begin_group(
                    g,
                    steps[g],
                    np.tile(weights[g], (4, 1)),
                    np.full((4, 1), mode, np.uint8),
                    np.full((4, 1), isolated),
                    active[g, :, None],
                    np.ones(16, bool),
                )
                for j in range(4):
                    for i in range(4):
                        receiver.push(g, j, i, 0, products[g, 4 * i + j])
            result = receiver.finish()[0]
            np.testing.assert_allclose(result, expected, rtol=2e-6, atol=1e-4)
            work = receiver.report()
            mul, vertical, spatial = expected_work(active, mode, isolated, layout)
            assert work["scalar_scale_multiplies"] == mul * outputs
            assert work["vertical_scalar_additions"] == vertical * outputs
            assert work["spatial_scalar_additions"] == spatial * outputs
            assert (
                work["retained_plane_bytes"]
                == (6 if layout == "spatial" else 7) * outputs * 4
            )
            assert work["policy_matrix_products"] == 0


@pytest.mark.parametrize("alpha,beta", [(1e30, 1e30), (1e-30, 1e-30)])
def test_failed_shared_scale_formation_is_charged_and_falls_back(alpha, beta):
    for mode in (1, 2):
        receiver = IsolatedAxisScatter(groups=1, windows=1, outputs=3)
        receiver.begin_group(
            0,
            np.full((16, 1), alpha, np.float32),
            np.full((16, 3), beta, np.float32),
            np.full((4, 1), mode, np.uint8),
            np.ones((4, 1), int),
            np.ones((16, 1), bool),
            np.ones(16, bool),
        )
        for j in range(4):
            for i in range(4):
                receiver.push(0, j, i, 0, np.zeros(3, np.float32))
        assert not receiver.finish().any()
        assert receiver.report()["scale_exception_fallbacks"] == 4
        assert receiver.report()["scalar_scale_multiplies"] == 4 * 3 * (
            5 if mode == 1 else 7
        )


def test_rejects_bad_scale_grouping_product_support_and_stream_order():
    receiver = IsolatedAxisScatter(groups=1, windows=1, outputs=2)
    steps = np.ones((16, 1), np.float32)
    weights = np.ones((16, 2), np.float32)
    mode = np.full((4, 1), 2, np.uint8)
    isolated = np.ones((4, 1), int)
    active = np.zeros((16, 1), bool)
    weights[4] = 2
    with pytest.raises(ValueError, match="prepared weights"):
        receiver.begin_group(
            0, steps, weights, mode, isolated, active, np.ones(16, bool)
        )
    weights[4] = 1
    steps[8] = 2
    with pytest.raises(ValueError, match="shared source"):
        receiver.begin_group(
            0, steps, weights, mode, isolated, active, np.ones(16, bool)
        )
    steps[8] = 1
    receiver.begin_group(0, steps, weights, mode, isolated, active, np.ones(16, bool))
    with pytest.raises(ValueError, match="known-zero"):
        receiver.push(0, 0, 0, 0, np.ones(2, np.float32))
    with pytest.raises(ValueError, match="K/j/i/window"):
        receiver.push(0, 0, 1, 0, np.zeros(2, np.float32))
    with pytest.raises(ValueError, match="all K"):
        receiver.finish()


@pytest.mark.parametrize("layout", ["spatial", "vertical"])
def test_leading_negative_actual_zero_uses_one_zero_subtraction(layout):
    receiver = IsolatedAxisScatter(groups=1, windows=1, outputs=2, layout=layout)
    active = np.zeros((16, 1), bool)
    active[8:12] = True
    receiver.begin_group(
        0,
        np.ones((16, 1), np.float32),
        np.ones((16, 2), np.float32),
        np.full((4, 1), 2, np.uint8),
        np.ones((4, 1), int),
        active,
        np.ones(16, bool),
    )
    for j in range(4):
        for i in range(4):
            receiver.push(0, j, i, 0, np.zeros(2, np.float32))
    assert not receiver.finish().view(np.uint32).any()
    assert receiver.report()["leading_scalar_negations"] > 0
