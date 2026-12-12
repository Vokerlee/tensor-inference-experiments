from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from coupled_ingress_moments import pair_metadata, variances


def test_positive_identical_columns_cancel_half_step_pair_variance():
    meta = pair_metadata(np.array([[1., 1.]]), [0])
    independent, coupled, lower = variances(np.array([[128, 128]]), np.array([[0]]), meta)
    assert independent.item() == .5 and coupled.item() == lower.item() == 0
    assert meta['maximum_correlation_squared'] == '1' and meta['correlation_upper_q256'] == 256


def test_negative_identical_columns_use_common_draws():
    meta = pair_metadata(np.array([[1., -1.]]), [0])
    independent, coupled, _ = variances(np.array([[64, 64]]), np.array([[0]]), meta)
    assert independent.item() == .375 and coupled.item() == 0


def test_orthogonal_columns_have_no_coupling_gain():
    meta = pair_metadata(np.eye(2), [0])
    independent, coupled, lower = variances(np.array([[64, 192]]), np.array([[0]]), meta)
    assert independent.item() == coupled.item() == lower.item() == .375
    assert meta['correlation_upper_q256'] == 0


def test_finite_bias_is_not_part_of_the_centered_variance():
    meta = pair_metadata(np.array([[1., 1.]]), [0])
    independent, coupled, _ = variances(np.array([[64, 64]]), np.array([[0]]), meta)
    bias_squared = (2 * (1 / 4 - 7 / 16))**2
    assert independent.item() + bias_squared == 33 / 64
    assert coupled.item() + bias_squared == 25 / 64
    assert (2 * 7 / 16)**2 == 49 / 64  # Separate unchanged RNE control.


def test_zero_columns_and_invalid_descriptors():
    meta = pair_metadata(np.zeros((2, 2)), [0])
    assert meta['correlation_upper_q256'] == 0
    assert variances(np.array([[1, 255]]), np.array([[0]]), meta)[1].item() == 0
    with pytest.raises(ValueError):
        pair_metadata(np.ones((2, 3)), [0])
    with pytest.raises(ValueError):
        pair_metadata(np.array([[.25, 1.]]), [0])
