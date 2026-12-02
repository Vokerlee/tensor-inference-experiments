"""Array identities retain layout-independent values and format distinctions."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity, verify_array_identity


def test_strided_and_contiguous_views_have_the_same_value_identity():
    values = np.arange(24, dtype=np.int16).reshape(4, 6).T
    expected = array_identity(values)
    verify_array_identity(values.copy(), expected)
    assert expected == array_identity(np.asfortranarray(values))


def test_shape_dtype_zero_sign_and_nan_payloads_remain_distinct():
    values = np.array([0.0, -0.0], np.float32)
    for different in (values.reshape(1, 2), values.astype(np.float64), values[::-1]):
        with pytest.raises(ValueError):
            verify_array_identity(different, array_identity(values))
    first = np.array([0x7FC00001], np.uint32).view(np.float32)
    second = np.array([0x7FC00002], np.uint32).view(np.float32)
    assert array_identity(first) != array_identity(second)


def test_empty_and_scalar_numeric_arrays_are_supported_but_objects_are_rejected():
    for values in (np.array(3, np.int8), np.empty((0, 3), np.float32)):
        verify_array_identity(values.copy(), array_identity(values))
    with pytest.raises(ValueError):
        array_identity(np.array([object()], dtype=object))
