"""Hand-exact byte boundaries, paid metadata and unsafe-source controls."""

from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from low_precision_observer import source_metadata
from native_receiving_kernels import high_product, low_product, source_codes, reconstructed_source
from native_scalar_gate import ScalarModel, UnsupportedArithmetic
from observer_representations import (encode_source, exact_bank, integer_norm,
                                      observe, prepare_bank, resource_prices)


def test_exact_planes_cover_asymmetric_endpoints_and_partial_tiles():
    coefficient = np.zeros((63, 300), dtype=np.int32)
    coefficient[0], coefficient[1], coefficient[2] = 129, -129, 32639
    prepared = prepare_bank(coefficient, [0, 0], 0)
    assert prepared[0][0, 0] == -127 and prepared[0][63, 0] == 1
    d = np.ones((1, 300), dtype=np.int32)
    bounds = np.array([16., np.sqrt(44, dtype=np.float32) * np.float32(1.000001)])
    _, value, _, _ = observe(d, np.zeros((1, 2), dtype=np.int32), *prepared[:3], bounds, 0)
    np.testing.assert_array_equal(value[:, :3], [[38700., -38700., 9791700.]])
    coefficient[0] = -32896
    bank = exact_bank(coefficient)
    assert bank[0, 0] == bank[63, 0] == -128
    coefficient[0] = 32640
    with pytest.raises(UnsupportedArithmetic):
        exact_bank(coefficient)


def test_integer_descriptor_has_exact_python_integer_oracle_and_paid_work():
    model = ScalarModel()
    value = integer_norm(np.array([[127, -128]], dtype=np.int32), np.int32(-4), model)
    assert F(float(value)) ** 2 >= F(32513, 256)
    assert model.work['integer_square'] == 2 and model.work['integer_add'] == 1
    assert model.work['convert_fp32'] == 1


def test_receiving_bridge_can_omit_unused_residual_statistics_without_changing_radius():
    x = np.array([[1., -.9921875, 0.]], dtype=np.float32)
    code, se = source_codes(x)
    q = reconstructed_source(code, se)
    w = np.ones((3, 3), dtype=np.int32)
    original = source_metadata(x, q, se, w, [0])
    receiving_only = source_metadata(x, q, se, w, [0], include_residual=False)
    assert original['kernel_radius'] == receiving_only['kernel_radius']
    assert receiving_only['residual_bound'] is None
    assert receiving_only['model'].work['mul'] < original['model'].work['mul']


def test_constructed_unsafe_source_has_hand_exact_positive_reference():
    x = np.array([[63 / 64, -125 / 128, -1 / 128, 1., 2. ** -12]], dtype=np.float32)
    w = np.array([[1, 1, 1, 0, 1]], dtype=np.int32)
    code, se = source_codes(x)
    q = reconstructed_source(code, se)
    high = high_product(x, w.astype(np.float32))
    low = low_product(code, se, w, [0])
    assert high.item() == 2. ** -12 and low.item() == 1 / 64
    assert (low.item() - high.item()) / high.item() == 63
    d, _, bounds, rho, _ = encode_source(x, q, se, w, [0])
    assert np.abs(d).max() <= 64 and bounds[0] > 0 and rho > 0


def test_resource_components_preserve_high_fallback_and_physical_outputs():
    a = np.ones((2, 2, 2, 4, 16), dtype=bool)
    r = resource_prices((16, 2880, 1152), 1024, a)
    assert r['enabled'][1]
    np.testing.assert_allclose(r['issue_cost'], r['high_issue_fraction'] + r['low_issue_fraction'])
    rejected = resource_prices((16, 2880, 1152), 1024, ~a)
    np.testing.assert_allclose(rejected['high_issue_fraction'] - r['high_issue_fraction'], 1)
    np.testing.assert_array_equal(rejected['low_issue_fraction'], r['low_issue_fraction'])
    assert np.isclose(r['fp32_return_bytes'][1, 0, 0, 0, 0, 0], r['issue_cost'][1, 0, 0, 0, 0, 0] * 16 * 23 * 9 * 512)
