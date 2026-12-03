"""Matched POT arithmetic and independent general-scale containment checks."""

from fractions import Fraction
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from projection_scale_formats import encode_source
from projection_risk_torch import encode, source_grid


def test_pot_adapter_matches_existing_rne_nonzero_bytes_and_canonicalizes_zero():
    source = torch.randn(
        4, 513, generator=torch.Generator().manual_seed(30719)
    ).bfloat16()
    original_scale, original_active = source_grid(source)
    original = encode(source, original_scale, rounding="rne")
    restored, scale, active = encode_source(source, format="pot")
    assert torch.equal(scale, original_scale) and torch.equal(active, original_active)
    nonzero = original != 0
    assert torch.equal(restored, original)
    assert torch.equal(
        restored[nonzero].view(torch.int16), original[nonzero].view(torch.int16)
    )
    assert not torch.signbit(restored[~nonzero]).any()


def test_linear_scales_are_minimal_contained_fp32_values_and_zero_groups_are_inactive():
    source = torch.tensor(
        [[0, 0, 0], [1, -3.25, 2], [127, 17, -1]], dtype=torch.bfloat16
    )
    restored, scales, active, codes = encode_source(source, group=3, return_codes=True)
    assert active[:, 0].tolist() == [False, True, True]
    assert scales[0, 0] == 1 and not restored[0].any()
    assert codes.dtype == torch.int8 and codes.shape == (3, 1, 3)
    for row in (1, 2):
        exact = Fraction(float(source[row].float().abs().max())) / 127
        step = scales[row, 0]
        assert Fraction(float(step)) >= exact
        previous = torch.nextafter(step, torch.tensor(0.0))
        assert Fraction(float(previous)) < exact


def test_narrower_scale_does_not_imply_lower_error_for_every_fixed_vector():
    source = torch.tensor([[32.0, 64.0, 120.0]], dtype=torch.float32)
    power, _, _ = encode_source(source, format="pot", group=3)
    linear, _, _ = encode_source(source, format="linear", group=3)
    assert torch.equal(power, source)
    assert not torch.equal(linear, source)


@pytest.mark.parametrize("format", ["pot", "dyadic3", "linear"])
def test_general_scale_reconstruction_keeps_final_bf16_store_explicit(format):
    source = torch.tensor([[0.5, -1.75, 4.25, -0.125]], dtype=torch.bfloat16)
    restored, scale, _, codes = encode_source(
        source, format=format, group=4, return_codes=True
    )
    reference = (codes.float() * scale[..., None]).flatten(1).bfloat16()
    assert restored.dtype == source.dtype
    assert torch.equal(restored.view(torch.int16), reference.view(torch.int16))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1e-40])
def test_unsupported_source_domains_are_rejected(value):
    with pytest.raises(ValueError):
        encode_source(torch.tensor([[value]], dtype=torch.float32))
