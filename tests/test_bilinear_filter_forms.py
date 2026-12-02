"""Exact coefficient verification must reject plausible but incorrect filters."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bilinear_filter_forms import BilinearForms


def test_serialized_metadata_preserves_exact_forms_without_float_conversion():
    forms = BilinearForms([[1]], [[2]], [[3]], 6)
    metadata = forms.metadata()
    stored = metadata["forms"]
    restored = BilinearForms(
        stored["source"],
        stored["kernel"],
        stored["output"],
        metadata["output_denominator"],
    )
    assert restored.verify() == 1
    assert metadata["exact_identity_entries"] == 1
    assert metadata["nonzero_coefficients"] == {"source": 1, "kernel": 1, "output": 1}


def test_exact_single_cell_filter_and_immutable_coefficients():
    value = np.array([[1]], dtype=np.int64)
    form = BilinearForms(value, value, value)
    value[0, 0] = 9
    assert form.verify() == 1
    assert (form.products, form.extent, form.kernel_size, form.tile) == (1, 1, 1, 1)
    assert not form.source.flags.writeable


def test_wrong_output_scale_fails_complete_identity():
    one = np.array([[1]], dtype=np.int64)
    form = BilinearForms(one, one, one)
    with pytest.raises(ValueError, match="identity"):
        replace(form, denominator=2).verify()


@pytest.mark.parametrize(
    "bad",
    [np.ones((1, 1)), np.ones((1, 2), dtype=np.int64), np.ones((0, 1), dtype=np.int64)],
)
def test_invalid_or_nonspatial_forms_are_rejected(bad):
    one = np.array([[1]], dtype=np.int64)
    with pytest.raises(ValueError):
        BilinearForms(bad, one, one)


def test_potential_integer_overflow_is_rejected_before_contraction():
    one = np.array([[1]], dtype=np.int64)
    form = BilinearForms(
        np.array([[2**62]], dtype=np.int64), one, np.array([[4]], dtype=np.int64)
    )
    with pytest.raises(ValueError, match="exceed INT64"):
        form.verify()
