"""Shared norm identity, exact shift errors and nonmonotone-grid witnesses."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_precision_budget import (
    observe as observe_single,
    unpack as unpack_single,
    select,
)
from integer_precision_family import choose, map_query, observe, unpack


@pytest.mark.parametrize("group", [128, 256])
def test_linear_family_reuses_exact_single_query_states(group):
    fine = (
        np.random.default_rng(72)
        .integers(-127, 128, (3, 5, group), dtype=np.int16)
        .astype(np.int8)
    )
    family = observe(fine)
    upper4, upper6, norm = unpack(family)
    for width, upper in ((4, upper4), (6, upper6)):
        expected, expected_norm = unpack_single(observe_single(fine, parameter=width))
        assert np.array_equal(upper, expected) and np.array_equal(norm, expected_norm)
    assert family.payload_bytes == 3 * 5 * 8


@pytest.mark.parametrize("group", [128, 256])
def test_shift_family_exact_rational_increment_and_guard(group):
    fine = np.zeros((255, 1, group), dtype=np.int8)
    fine[:, 0, 0] = np.arange(-127, 128, dtype=np.int16)
    fine[:, 0, -1] = 127
    summary = observe(fine, mapping="shift")
    u4, u6, norm = unpack(summary)
    for width, upper in ((4, u4), (6, u6)):
        codes = map_query(fine, "shift", width)
        for index in range(len(fine)):
            residual = [
                int(c) * (1 << (8 - width)) - int(f)
                for c, f in zip(codes[index, 0], fine[index, 0], strict=True)
            ]
            exact = sum(Fraction(x) ** 2 for x in residual)
            assert exact == int(upper[index, 0])
    for exponent in range(2, 9):
        chosen = choose(summary, tolerance_bits=exponent, fp32_store_guard=True)
        for index, width in enumerate(chosen[:, 0]):
            if width < 8:
                squared = int((u4 if width == 4 else u6)[index, 0])
                assert Fraction(squared, int(norm[index, 0])) <= Fraction(
                    1, 1 << (2 * exponent)
                )
    assert summary.payload_bytes == 255 * 7


def test_lower_precision_can_pass_when_higher_precision_fails():
    fine = np.full((1, 1, 128), 18, dtype=np.int8)
    fine[0, 0, -1] = 127
    assert select(observe_single(fine, parameter=4), tolerance_bits=7).item()
    assert not select(observe_single(fine, parameter=6), tolerance_bits=7).item()
    assert choose(observe(fine), tolerance_bits=7).item() == 4


def test_shift_clips_to_actual_signed_storage_domain_and_rejects_bad_padding():
    fine = np.zeros((1, 1, 128), dtype=np.int8)
    fine[0, 0, :2] = [-127, 127]
    assert map_query(fine, "shift", 4)[0, 0, :2].tolist() == [-8, 7]
    assert map_query(fine, "shift", 6)[0, 0, :2].tolist() == [-32, 31]
    for mapping in ("linear", "shift"):
        summary = observe(fine, mapping=mapping)
        corrupt = summary.payload.copy()
        corrupt[..., -1] |= 128
        with pytest.raises(ValueError, match="padding"):
            unpack(replace(summary, payload=corrupt))
