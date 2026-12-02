"""Basis identities and direct integer correlation for tensor-product forms."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from symbolic_fourier_46 import sfc4_46
from tensor_filter_forms import TensorFilter, axis_f2, lift_spatial, tensor_product


def test_exact_3d_baselines_cover_every_basis_coefficient():
    axis = axis_f2()
    full = tensor_product(axis, tensor_product(axis, axis))
    hybrid = tensor_product(axis, lift_spatial(sfc4_46()))
    assert (full.tile, full.extent, full.planes, full.denominator, full.verify()) == (
        (2, 2, 2),
        (4, 4, 4),
        64,
        8,
        13824,
    )
    assert (hybrid.tile, hybrid.extent, hybrid.planes, hybrid.verify()) == (
        (2, 4, 4),
        (4, 6, 6),
        184,
        124416,
    )


def test_tensor_product_matches_direct_three_axis_integer_correlation():
    forms = tensor_product(axis_f2(), lift_spatial(sfc4_46()))
    rng = np.random.default_rng(7467)
    source = rng.integers(-7, 8, forms.extent, dtype=np.int64)
    kernel = rng.integers(-7, 8, forms.kernel_shape, dtype=np.int64)
    bilinear = (forms.source @ source.ravel()) * (forms.kernel @ kernel.ravel())
    numerator = (bilinear @ forms.output).reshape(forms.tile)
    direct = np.empty(forms.tile, np.int64)
    for index in np.ndindex(*forms.tile):
        window = source[
            tuple(slice(i, i + k) for i, k in zip(index, forms.kernel_shape))
        ]
        direct[index] = (window * kernel).sum()
    assert np.array_equal(numerator, direct * forms.denominator)


def test_descriptors_copy_and_freeze_their_input_arrays():
    original = axis_f2()
    source = original.source.copy()
    forms = replace(original, source=source)
    source[0, 0] = 99
    assert forms.source[0, 0] == 1
    with pytest.raises(ValueError):
        forms.kernel[0, 0] = 99


@pytest.mark.parametrize(
    "bad",
    [
        "shape",
        "dimension",
        "float",
        "boolean",
        "zero",
        "denominator",
        "identity",
        "overflow",
    ],
)
def test_rejects_malformed_or_unsafe_descriptors(bad):
    forms = axis_f2()
    with pytest.raises(ValueError):
        if bad == "shape":
            replace(forms, kernel=forms.kernel[:, :2])
        elif bad == "dimension":
            replace(forms, tile=(2, 2))
        elif bad == "float":
            replace(forms, source=forms.source.astype(float))
        elif bad == "boolean":
            replace(forms, tile=(True,))
        elif bad == "zero":
            replace(forms, denominator=0)
        elif bad == "denominator":
            tensor_product(replace(forms, denominator=1 << 62), forms)
        elif bad == "identity":
            replace(forms, denominator=3).verify()
        else:
            replace(forms, source=forms.source * (1 << 60)).verify()
