"""Exact scalar-code bounds, integer decisions, pruning and byte-layout checks."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ltx_source_storage import step_for
from integer_precision_budget import coarse_table, map_codes, observe, select, unpack


@pytest.mark.parametrize("width", range(2, 8))
def test_every_fine_code_has_conservative_increment_and_selection(width):
    fine = np.repeat(np.arange(-127, 128, dtype=np.int8)[:, None, None], 256, axis=2)
    summary = observe(fine, parameter=width)
    upper, norm = unpack(summary)
    coarse = map_codes(fine, kind="linear", parameter=width)
    limit = 2 ** (width - 1) - 1
    assert summary.payload_bytes == len(fine) * 6
    for maximum in (np.float32(2**-119), np.float32(127), np.finfo(np.float32).max):
        s8 = Fraction(float(step_for(float(maximum), "linear", 8)))
        sb = Fraction(float(step_for(float(maximum), "linear", width)))
        for row in range(len(fine)):
            delta = 256 * (s8 * int(fine[row, 0, 0]) - sb * int(coarse[row, 0, 0])) ** 2
            assert delta <= (s8 / limit) ** 2 * int(upper[row, 0])
            for exponent in (2, 4, 8):
                if select(summary, tolerance_bits=exponent)[row, 0]:
                    assert delta * (1 << (2 * exponent)) <= s8**2 * int(norm[row, 0])


def test_pruning_matches_exact_integer_source_error_and_zero_group():
    fine = np.tile(np.arange(-127, 129, dtype=np.int16), (2, 1))
    fine[fine == 128] = 127
    fine = fine.astype(np.int8).reshape(2, 1, 256)
    summary = observe(fine, kind="prune", parameter=2)
    upper, norm = unpack(summary)
    assert upper[:, 0].tolist() == [10, 10]
    assert np.array_equal(norm[:, 0], (fine.astype(np.int32) ** 2).sum((1, 2)))
    assert select(summary, tolerance_bits=6).all()
    zero = observe(np.zeros((1, 1, 128), dtype=np.int8))
    assert select(zero, tolerance_bits=8).all()


def test_constant_coarse_table_and_packet_contracts():
    assert coarse_table(4)[[0, 127, 254]].tolist() == [-7, 0, 7]
    good = observe(np.ones((1, 1, 256), dtype=np.int8))
    bad = good.payload.copy()
    bad[..., 5] |= 128
    with pytest.raises(ValueError, match="padding"):
        unpack(replace(good, payload=bad))
    with pytest.raises(ValueError):
        observe(np.full((1, 1, 256), -128, dtype=np.int8))
    for invalid in (1, 9, True, 3.0):
        with pytest.raises(ValueError):
            select(good, tolerance_bits=invalid)


def test_guard_covers_fine_and_candidate_fp32_rounding_for_all_tolerances():
    unit = Fraction(1, 1 << 24)
    for exponent in range(2, 9):
        tau = Fraction(1, 1 << exponent)
        upper_ratio = ((1 + unit) * tau * (1 - Fraction(1, 1 << 14)) + 2 * unit) / (
            1 - unit
        )
        assert upper_ratio <= tau


def test_budget_equality_can_fail_after_fp32_store_but_guard_declines():
    fine = np.zeros((1, 1, 256), dtype=np.int8)
    fine[0, 0, :8] = [1, 1, 1, 1, 127, 11, 11, 3]
    summary = observe(fine, kind="prune", parameter=1)
    upper, norm = unpack(summary)
    assert upper.item() == 4 and norm.item() == 16384
    assert select(summary, tolerance_bits=6).item()
    assert not select(summary, tolerance_bits=6, fp32_store_guard=True).item()
    witnessed = False
    for raw in range(0x3F80, 0x4000):
        maximum = (np.array(raw, dtype=np.uint32) << 16).view(np.float32).item()
        scale = step_for(maximum, "linear", 8)
        reconstructed = np.multiply(
            fine.astype(np.float32), scale, dtype=np.float32
        ).ravel()
        actual_norm = sum(Fraction(float(x)) ** 2 for x in reconstructed)
        removed = 4 * Fraction(float(scale)) ** 2
        witnessed |= removed * 4096 > actual_norm
    assert witnessed
