from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from batched_axis_scatter import BatchedAxisScatter
from axis_scaled_scatter import AxisScaledScatter
from supported_axis_scatter import SupportedAxisScatter


@pytest.mark.parametrize("precombine", [False, True])
@pytest.mark.parametrize("outputs", [7, 128])
def test_batched_column_matches_existing_vector_retirement_bits_and_scale_work(
    precombine, outputs
):
    rng = np.random.default_rng(882)
    shape = dict(groups=2, windows=16, outputs=outputs)
    batch = BatchedAxisScatter(**shape, precombine=precombine)
    reference = (
        SupportedAxisScatter(**shape, precombine=True)
        if precombine
        else AxisScaledScatter(**shape)
    )
    for g in range(2):
        alpha = (
            np.broadcast_to(
                rng.uniform(0.001, 0.1, (4, 16)).astype(np.float32)[None], (4, 4, 16)
            )
            .reshape(16, 16)
            .copy()
        )
        beta = (
            np.broadcast_to(
                rng.uniform(0.001, 0.01, (4, outputs)).astype(np.float32)[None],
                (4, 4, outputs),
            )
            .reshape(16, outputs)
            .copy()
        )
        active = rng.random((16, 16)) > 0.4
        flags = rng.random((4, 16)) > 0.5
        for r in (batch, reference):
            r.begin_group(g, alpha, beta, flags, active, np.ones(16, bool))
        for j in range(4):
            p = rng.integers(-100000, 100001, (4, 16, outputs)).astype(np.float32)
            p[~active[np.arange(4) * 4 + j]] = 0
            batch.push_column(g, j, p)
            for i in range(4):
                for m in range(16):
                    reference.push(g, j, i, m, p[i, m].copy())
    np.testing.assert_array_equal(
        batch.finish().view(np.uint32), reference.finish().view(np.uint32)
    )
    for field in (
        "source_scale_scalar_multiplies",
        "weight_scale_scalar_multiplies",
        "output_scale_vectors",
    ):
        assert batch.report()[field] == reference.report()[field]


def test_batched_order_is_checked():
    r = BatchedAxisScatter(groups=1, windows=2, outputs=3)
    r.begin_group(
        0,
        np.ones((16, 2), np.float32),
        np.ones((16, 3), np.float32),
        np.zeros((4, 2), bool),
        np.ones((16, 2), bool),
        np.ones(16, bool),
    )
    with pytest.raises(ValueError):
        r.push_column(0, 1, np.zeros((4, 2, 3), np.float32))


@pytest.mark.parametrize("step", [1e30, 1e-30])
def test_batch_scale_exception_matches_existing_fallback_and_cost(step):
    batch = BatchedAxisScatter(groups=1, windows=2, outputs=3, precombine=True)
    vectors = SupportedAxisScatter(groups=1, windows=2, outputs=3, precombine=True)
    for r in (batch, vectors):
        r.begin_group(
            0,
            np.full((16, 2), np.float32(step)),
            np.full((16, 3), np.float32(step)),
            np.ones((4, 2), bool),
            np.ones((16, 2), bool),
            np.ones(16, bool),
        )
    for j in range(4):
        batch.push_column(0, j, np.zeros((4, 2, 3), np.float32))
        for i in range(4):
            for m in range(2):
                vectors.push(0, j, i, m, np.zeros(3, np.float32))
    np.testing.assert_array_equal(
        batch.finish().view(np.uint32), vectors.finish().view(np.uint32)
    )
    for key in (
        "source_scale_scalar_multiplies",
        "weight_scale_scalar_multiplies",
        "scale_exception_fallbacks",
    ):
        assert batch.report()[key] == vectors.report()[key]
