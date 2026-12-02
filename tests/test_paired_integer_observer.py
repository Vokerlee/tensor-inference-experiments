"""Independent scalar checks of integer arithmetic, bounds and cross-K state."""

from math import ldexp
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_error_model import Geometry, prepare as prepare_float
from paired_integer_observer import (
    FORMATS,
    fractional_codes,
    predict,
    prepare,
    round_shift,
)


@pytest.mark.parametrize("shift", [0, 1, 7, 14, 40])
def test_signed_ties_and_boundaries_against_python_round(shift):
    divisor = 1 << shift
    values = sorted(
        {
            sign * (n * divisor + offset)
            for sign in (-1, 1)
            for n in range(5)
            for offset in (0, divisor // 2, divisor - 1)
        }
    )
    actual = round_shift(torch.tensor(values), torch.tensor(shift))
    assert actual.tolist() == [round(value / divisor) for value in values]


def fixture(channels=257):
    g = torch.Generator().manual_seed(7403)
    weights = torch.randn(2, channels, 7, generator=g, dtype=torch.float64)
    difference = torch.randn(weights.shape, generator=g, dtype=torch.float64) / 37
    geometry = prepare_float(weights, difference, dtype=torch.float64)
    q = torch.randint(
        -127, 128, (2, 3, (channels + 255) // 256, 256), generator=g, dtype=torch.int8
    )
    e = torch.randint(-64, 65, q.shape, generator=g, dtype=torch.int8)
    q.flatten(-2)[..., channels:] = 0
    e.flatten(-2)[..., channels:] = 0
    scales = torch.rand(q.shape[:-1], generator=g) / 13 + 0.01
    return geometry, q, e, scales


@pytest.mark.parametrize("format", FORMATS)
def test_integer_state_and_energy_against_independent_scalar_executor(format):
    geometry, q, e, scales = fixture()
    packed = prepare(geometry, format)
    actual = predict(q, scales, e, packed, dtype=torch.float64)
    for plane in range(2):
        for row in range(3):
            states, energies = [], []
            for group in range(2):
                z = r = 0
                shift = int(packed.residual_shift[plane, group])
                for channel in range(256):
                    code, error = int(q[plane, row, group, channel]), int(
                        e[plane, row, group, channel]
                    )
                    zp, ze = packed.projection_codes[plane, group, channel].tolist()
                    rb, ra, rc = packed.residual_codes[plane, group, channel].tolist()
                    if format.startswith("ipot"):

                        def decode(tag):
                            return (
                                (1 if tag > 0 else -1) * (1 << (abs(tag) - 1))
                                if tag
                                else 0
                            )

                        zp, ze, rb, ra, rc = map(decode, (zp, ze, rb, ra, rc))
                    z += code * zp + error * ze
                    a = round((code * rb + error * ra) / (1 << shift))
                    b = round(((128 * code - error) * rc) / (1 << (7 + shift)))
                    r += a * a + b * b
                assert int(actual.projection_accumulator[plane, row, group]) == z
                assert int(actual.residual_accumulator[plane, row, group]) == r
                s = float(scales[plane, row, group])
                states.append(
                    s * ldexp(z, int(packed.projection_header[plane, group]) - 7)
                )
                energies.append(
                    s
                    * s
                    * ldexp(
                        r, 2 * (int(packed.residual_header[plane, group]) - 7 + shift)
                    )
                )
            assert float(actual.energy[plane, row]) == pytest.approx(
                sum(states) ** 2 + sum(energies), rel=3e-15
            )
    assert packed.runtime_metadata_bytes == sum(
        v.numel() * v.element_size() for v in packed.tensors.values()
    )
    assert packed.projection_codes.dtype == (
        torch.int16 if format == "int12-r12" else torch.int8
    )
    assert actual.work["integer_additions_before_reductions"] == 4 * q.numel()
    assert actual.work["integer_reduction_additions"] == 2 * 255 * scales.numel()
    assert actual.work["source_fractional_residual_extra_divisions"] == 0
    if format.startswith("ipot"):
        assert actual.work["integer_coefficient_multiplications"] == 0
        assert actual.work["integer_coefficient_shift_selections"] == 5 * q.numel()


def test_projection_is_summed_across_k_groups_before_squaring():
    weight = torch.ones(1, 257, 1, dtype=torch.float64)
    geometry = prepare_float(weight, torch.zeros_like(weight), dtype=torch.float64)
    q = torch.zeros(1, 1, 2, 256, dtype=torch.int8)
    e = torch.zeros_like(q)
    e[0, 0, 0, 0], e[0, 0, 1, 0] = 32, -32
    actual = predict(
        q, torch.ones(q.shape[:-1]), e, prepare(geometry), dtype=torch.float64
    )
    assert actual.projection_accumulator[0, 0, 0] != 0
    assert torch.count_nonzero(actual.energy) == 0
    assert torch.count_nonzero(actual.residual_accumulator) == 0


@pytest.mark.parametrize("format", FORMATS)
def test_extreme_codes_preserve_analytic_narrow_bounds(format):
    geometry, q, e, scales = fixture(256)
    q.fill_(127)
    e.fill_(-64)
    packed = prepare(geometry, format)
    result = predict(q, scales, e, packed)
    limit = (1 << (packed.component_bits - 1)) - 1
    assert result.first_components.abs().max() <= limit
    assert result.second_components.abs().max() <= limit
    assert result.residual_accumulator.max() <= 512 * limit**2
    if packed.component_bits == 12:
        assert 512 * limit**2 < 2**31
    else:
        assert 512 * limit**2 > 2**31  # This control requires a wider accumulator.


def test_fractional_reuse_preserves_signed_nearest_even_ties():
    normalized = torch.tensor([-126.5, -1.5, -0.5, 0.5, 1.5, 126.5])
    q = normalized.round().to(torch.int8)
    assert fractional_codes(normalized, q).tolist() == [64, -64, 64, -64, 64, -64]
    with pytest.raises(ValueError, match="range"):
        fractional_codes(torch.tensor([128.0]), torch.tensor([127], dtype=torch.int8))


def test_zero_geometry_and_range_errors_are_explicit():
    zero = torch.zeros(1, 7, 3, dtype=torch.float64)
    geometry = prepare_float(zero, zero, dtype=torch.float64)
    packed = prepare(geometry)
    q = torch.zeros(1, 1, 1, 256, dtype=torch.int8)
    assert predict(q, torch.ones(q.shape[:-1]), q, packed).energy.item() == 0
    bad = q.clone()
    bad[..., 0] = -128
    with pytest.raises(ValueError, match="bounded"):
        predict(bad, torch.ones(q.shape[:-1]), q, packed)
    with pytest.raises(ValueError, match="positive"):
        predict(q, torch.zeros(q.shape[:-1]), q, packed)
    with pytest.raises(ValueError, match="rank-one"):
        prepare(prepare_float(zero, zero, rank=0))


def test_pot_midpoint_rules_and_shift_tag_bounds_are_explicit():
    from dataclasses import replace

    values = torch.tensor([0, 0.5, 0.75, 1, 1.5, 3, 6, 64], dtype=torch.float64)
    geometry = Geometry(
        values[None, :, None],
        torch.zeros(1, 8, 1),
        torch.zeros(1, 8, 3),
        torch.empty(0),
    )
    packed = prepare(geometry, "ipot8-r12")
    assert packed.projection_header.item() == 0
    assert packed.projection_codes[0, 0, :8, 1].tolist() == [0, 0, 1, 1, 1, 2, 3, 7]
    bad = packed.projection_codes.clone()
    bad[0, 0, 0, 0] = 127
    q = torch.zeros(1, 1, 1, 256, dtype=torch.int8)
    with pytest.raises(ValueError, match="shift tags"):
        predict(q, torch.ones(q.shape[:-1]), q, replace(packed, projection_codes=bad))
