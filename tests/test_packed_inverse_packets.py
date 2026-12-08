from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from packed_inverse_packets import plan, compile_plan, materialize, bank_reads, screen
from packed_inverse_packets import ADMISSION, lookup


@pytest.mark.parametrize("channels", [32, 64, 128, 256])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("outlier", range(4))
def test_packet_integer_sums_match_coordinate_dots_and_all_support_masks(
    channels, mode, outlier
):
    rng = np.random.default_rng(channels + outlier)
    codes = rng.integers(-127, 128, (4, 16, channels), dtype=np.int32)
    for row in range(16):
        for coordinate in range(4):
            if not (row >> coordinate) & 1:
                codes[coordinate, row] = 0
    weights = rng.integers(-127, 128, (4, channels, 5), dtype=np.int32)
    products = codes.astype(np.int64) @ weights.astype(np.int64)
    expected = (
        {f"p{i}": products[i] for i in range(4)}
        if mode == 0
        else dict(
            a=products[0] + products[1] + products[2],
            b=products[1] - products[2] - products[3],
        )
    )
    if mode == 2:
        expected["isolated"] = products[outlier]
        if outlier in (0, 1, 2):
            expected["a"] -= products[outlier]
        if outlier in (1, 2, 3):
            expected["b"] -= (1 if outlier == 1 else -1) * products[outlier]
    count = np.zeros(16, int)
    for source_signs in (False, True):
        actual = {name: np.zeros_like(value) for name, value in expected.items()}
        for packet in compile_plan(channels, mode, outlier):
            lhs = materialize(
                codes, packet, np.arange(16), signs_on_source=source_signs
            )
            rhs = np.concatenate(
                [
                    weights[i, first:last] * (1 if source_signs else sign)
                    for i, sign, first, last in packet.segments(channels)
                ]
            )
            assert lhs.dtype == np.int8 and 1 <= lhs.shape[1] <= 256
            returned = lhs.astype(np.int64) @ rhs.astype(np.int64)
            for role, polarity in packet.routes:
                actual[role] += polarity * returned
            if not source_signs:
                count += np.any(lhs != 0, axis=1)
        for role in expected:
            np.testing.assert_array_equal(actual[role], expected[role])
    measured = screen(codes, np.full(16, mode), np.full(16, outlier))
    np.testing.assert_array_equal(measured["packed_vectors_per_row"], count)
    np.testing.assert_array_equal(
        measured["unpacked_vectors_per_row"], [int(i).bit_count() for i in range(16)]
    )
    assert (
        measured["totals"]["guarded"]["issue_vectors"]
        <= measured["totals"]["unpacked"]["issue_vectors"]
    )


@pytest.mark.parametrize("outlier", [1, 2])
def test_c128_interior_pairs_are_conflict_free_under_declared_bank_map(outlier):
    codes = np.full((4, 3, 128), 127, np.int32)
    for packet in plan(128, 2, outlier):
        np.testing.assert_array_equal(bank_reads(codes, packet, np.arange(3)), 1)
    result = screen(codes, np.full(3, 2), np.full(3, outlier))
    assert result["totals"]["unpacked"]["issue_vectors"] == 12
    assert result["totals"]["guarded"]["issue_vectors"] == 9
    assert all(result["admitted"])


def test_zero_coordinate_baseline_and_large_k_can_erase_packet_gain():
    codes = np.ones((4, 2, 256), np.int32)
    codes[2] = 0
    result = screen(codes, np.full(2, 2), np.ones(2, int))
    assert result["totals"]["unpacked"]["issue_vectors"] == 6
    assert result["totals"]["packed"]["issue_vectors"] == 6
    assert not any(result["admitted"])
    codes = codes[:, :, :128].copy()
    result = screen(codes, np.full(2, 2), np.ones(2, int))
    assert not any(result["admitted"])


def test_endpoint_packet_conflicts_are_visible_and_not_free_bandwidth():
    codes = np.ones((4, 1, 128), np.int32)
    result = screen(codes, np.full(1, 2), np.zeros(1, int))
    assert result["totals"]["packed"]["issue_vectors"] == 4
    assert result["totals"]["packed"]["hypothetical_bank_cycles"] == 5
    assert not result["admitted"][0]
    with pytest.raises(ValueError):
        screen(np.ones((4, 1, 17), np.int32), np.zeros(1, int), np.zeros(1, int))


def test_common_tail_is_reused_and_full_c128_matches_fixed_isolate1_contexts():
    full = compile_plan(128, 1)
    split = compile_plan(128, 2, 1)
    assert len(full) == len(split) == 3
    assert {p.weight_key(128) for p in full} == {p.weight_key(128) for p in split}
    assert sorted(len(p.routes) for p in full) == [1, 1, 2]
    assert len(compile_plan(256, 1)) == len(compile_plan(256, 2, 1)) == 4
    codes = np.ones((4, 1, 128), np.int32)
    result = screen(codes, np.ones(1, int), np.zeros(1, int))
    assert result["totals"]["guarded"]["issue_vectors"] == 3


def test_fixed_boolean_table_is_readonly_and_invalid_modes_reject():
    assert ADMISSION.size == 1024 and not ADMISSION.flags.writeable
    assert not ADMISSION[:, 3].any()
    assert not ADMISSION[:, 0].any()
    flags = np.ones((4, 1), bool)
    with pytest.raises(ValueError):
        lookup(flags, np.full(1, 3), np.zeros(1, int), 128)
