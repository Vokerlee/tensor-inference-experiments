"""Packed coefficient values, rounding rules, headers and invalid codes."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coefficient_codecs import encode, decode


@pytest.mark.parametrize("format", ["pot", "dyadic3"])
def test_exact_power_coefficients_share_plane_field_headers(format):
    source = torch.tensor([[[8.0, -0.5], [4.0, 0.0], [2.0, -2.0]]], dtype=torch.float64)
    packed = encode(source, format)
    torch.testing.assert_close(
        decode(packed, dtype=torch.float64), source, rtol=0, atol=0
    )
    width = 1 if format == "pot" else 2
    assert packed.metadata_bytes == source.numel() * width + 4
    assert packed.exponents.tolist() == [[3, 1]]


def test_pot_nearest_midpoint_prefers_smaller_magnitude():
    source = torch.tensor([[[1.0], [0.75], [0.7501], [-0.75]]], dtype=torch.float64)
    torch.testing.assert_close(
        decode(encode(source, "pot"), dtype=torch.float64),
        torch.tensor([[[1.0], [0.5], [1.0], [-0.5]]], dtype=torch.float64),
        rtol=0,
        atol=0,
    )


def test_dyadic_mantissa_rounds_ties_to_even():
    source = torch.tensor(
        [[[1.0], [0.53125], [0.59375], [-0.59375]]], dtype=torch.float64
    )
    expected = torch.tensor([[[1.0], [0.5], [0.625], [-0.625]]], dtype=torch.float64)
    torch.testing.assert_close(
        decode(encode(source, "dyadic3"), dtype=torch.float64), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("format", ["pot", "dyadic3"])
def test_zero_and_relative_underflow_are_explicit(format):
    source = torch.tensor([[[1.0, 0.0], [2.0**-127, 0.0]]], dtype=torch.float64)
    expected = source.clone()
    expected[0, 1, 0] = 0
    torch.testing.assert_close(
        decode(encode(source, format), dtype=torch.float64), expected, rtol=0, atol=0
    )


def test_invalid_pot_and_noncanonical_dyadic_words_are_rejected():
    pot = encode(torch.ones(1, 1, 1), "pot")
    with pytest.raises(ValueError):
        decode(replace(pot, codes=torch.full((1, 1, 1), -128, dtype=torch.int8)))
    dyadic = encode(torch.ones(1, 1, 1), "dyadic3")
    for word in (1024, 1, 2048, -1):
        with pytest.raises(ValueError):
            decode(
                replace(dyadic, codes=torch.full((1, 1, 1), word, dtype=torch.int16))
            )


def test_overflowing_header_is_not_silently_clipped():
    packed = encode(torch.ones(1, 1, 1), "pot")
    with pytest.raises(ValueError):
        decode(replace(packed, exponents=torch.full((1, 1), 32767, dtype=torch.int16)))
