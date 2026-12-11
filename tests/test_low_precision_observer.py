"""Boundary cases that distinguish the new observer's declared contract."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from low_precision_observer import (gram_descriptor, observe, prepare_observer,
                                    resource_prices, source_metadata)
from native_receiving_kernels import reconstructed_source, source_codes
from native_scalar_gate import UnsupportedArithmetic


def test_gram_covers_correlated_rows_and_cancellation():
    values = np.array([[1., -1., 2.], [1., -1., 2.], [0., 0., 0.]], dtype=np.float32)
    bound, gram, work = gram_descriptor(values)
    np.testing.assert_array_equal(gram, values @ values.T)
    assert bound >= np.linalg.norm(values.astype(float), 2)
    assert work['gram_result_read_bytes'] == 36
    assert bound < np.linalg.norm(values.astype(float), 'fro') * 1.001


def test_residual_known_grid_and_partial_last_tile():
    x = np.tile(np.array([1., 1.0078125, -1.0078125, 0.], dtype=np.float32), (2, 65))[:, :259]
    codes, steps = source_codes(x)
    q = reconstructed_source(codes, steps)
    coefficient = np.tile(np.arange(259, dtype=np.int32), (63, 1))
    prepared = prepare_observer(coefficient, [0, 0])
    metadata = source_metadata(x, q, steps, np.ones((128, 259), dtype=np.int32), [0, 0])
    observation, radii, native, _, dcode = observe(x, q, steps, prepared, metadata)
    assert np.abs(dcode).max() <= 64
    truth = (q.astype(float) - x) @ prepared['original'].astype(float).T
    assert np.linalg.norm(observation.astype(float) - truth) <= radii[0]
    assert native >= 0 and len(radii) == 4
    assert metadata['residual_bound'] >= np.linalg.norm(q.astype(float) - x)


def test_non_bf16_remainder_fails_closed():
    coefficient = np.full((63, 256), 100001, dtype=np.int32)
    # A containing grid has a remainder of 351, which BF16 cannot represent.
    with pytest.raises(UnsupportedArithmetic):
        prepare_observer(coefficient, [0])


def test_small_geometry_off_and_streamed_63_row_gram_price():
    accepted = np.ones((4, 2, 4, 16), dtype=bool)
    issue, _, on, _ = resource_prices((128, 768, 192), 128, accepted)
    assert not on.any() and np.all(issue == 1)
    issue, _, on, _ = resource_prices((16, 2880, 1152), 1024, accepted)
    assert on[1, 1]
    assert np.isclose(issue[1, 1, 1, 3, 0] - issue[1, 0, 1, 3, 0], 63 / (1024 * 9))
    rejected = np.zeros_like(accepted)
    rejected_issue = resource_prices((16, 2880, 1152), 1024, rejected)[0]
    assert np.allclose(rejected_issue[1] - issue[1], 1)
