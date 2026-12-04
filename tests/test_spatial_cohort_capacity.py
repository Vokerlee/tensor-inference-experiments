"""Storage boundaries and optimality against independently enumerated cuts."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_cohort_capacity import CapacityContract, SourceLayout, footprint, plan


def exhaustive_cohorts(lengths, argument, result, scratch):
    """Small independent partition optimum, with explicit format reservations."""
    best = [0] + [10**6] * len(lengths)
    for stop in range(1, len(lengths) + 1):
        for start in range(stop):
            count = stop - start
            directory = (4 * (count + 1) + 63) // 64 * 64
            cache = (4 * count + 63) // 64 * 64
            peak_a = sum(lengths[start:stop]) + directory + cache + 32832 + scratch
            peak_c = 16 * count * 128 * 4 + 16384
            if peak_a <= argument and peak_c <= result:
                best[stop] = min(best[stop], best[start] + 1)
    return best[-1]


def test_variable_packets_match_exhaustive_partition_optimum():
    rng = np.random.default_rng(42)
    for _ in range(80):
        lengths = tuple(int(value) * 64 for value in rng.integers(1, 200, 8))
        argument = int(rng.integers(45000, 90000))
        result = int(rng.integers(24576, 65537))
        source = SourceLayout(768, len(lengths), packet_lengths=lengths)
        contract = CapacityContract(argument, result, 4096, 16384)
        actual = plan(source, contract)
        optimum = exhaustive_cohorts(lengths, argument, result, 4096)
        assert actual["feasible"] == (optimum < 10**6)
        if actual["feasible"]:
            assert actual["cohort_count"] == optimum
            assert sum(row["dense_rows"] for row in actual["cohorts"]) == 128
            for row in actual["cohorts"]:
                assert row["argument_peak_bytes"] <= argument
                assert row["result_peak_bytes"] <= result


def test_continuous_direct_baseline_avoids_per_packet_burst_padding():
    source = SourceLayout(768, 2, direct_bits=6)
    assert source.source_bytes(0, 2) == 3 * 6208
    assert source.source_bytes(0, 1) == 3 * 3136
    assert source.source_bytes(0, 2) < 2 * source.source_bytes(0, 1)


def test_odd_bit_direct_streams_are_storage_controls_for_int8_products():
    for bits in (5, 7):
        source = SourceLayout(768, 2, direct_bits=bits)
        expected = 3 * ((32 * (2 + 32 * bits) + 63) // 64 * 64)
        assert source.source_bytes(0, 2) == expected
        outcome = plan(source, CapacityContract(1 << 20, 1 << 20))
        assert outcome["rhs_array_programming_events"] == 3


def test_scratch_and_dense_state_cap_can_erase_a_compression_advantage():
    direct = SourceLayout(768, 600, direct_bits=6)
    small = SourceLayout(768, 600, packet_lengths=(64,) * 600)
    tight = CapacityContract(2 << 20, 2 << 20, 40000, 57344)
    compressed = plan(small, tight)
    assert compressed["cohort_count"] == 3
    assert all(
        row["dense_rows"] <= (2**21 - 57344) // 512 for row in compressed["cohorts"]
    )
    assert compressed["final_fp32_output_bytes"] == 600 * 16 * 512
    assert plan(direct, tight)["cohort_count"] == 3
    raw = footprint(small, tight, 0, 100)
    assert raw["argument_peak_bytes"] == sum(
        raw[key]
        for key in (
            "source_bytes",
            "mode_cache_bytes",
            "rhs_reserved_bytes",
            "encoder_workspace_bytes",
        )
    )


def test_weight_residency_saves_backing_fetches_but_not_context_programming():
    source = SourceLayout(768, 300, direct_bits=6)
    one = plan(source, CapacityContract(1 << 20, 1 << 20))
    full = plan(source, CapacityContract(1 << 20, 1 << 20, rhs_residency="all-groups"))
    assert one["cohort_count"] == full["cohort_count"] == 3
    assert (
        one["rhs_array_programming_events"] == full["rhs_array_programming_events"] == 9
    )
    assert one["rhs_backing_fetch_events"] == 9
    assert full["rhs_backing_fetch_events"] == 3
    single = plan(
        SourceLayout(256, 300, direct_bits=6), CapacityContract(1 << 20, 65536)
    )
    assert single["cohort_count"] > 1
    assert (
        single["rhs_array_programming_events"]
        == single["rhs_backing_fetch_events"]
        == 1
    )


def test_failure_rejects_a_packet_larger_than_the_available_memory():
    source = SourceLayout(768, 1, packet_lengths=(64000,))
    assert not plan(source, CapacityContract(65536, 65536))["feasible"]
    assert not plan(source, CapacityContract(1 << 20, 8191))["feasible"]
    with pytest.raises(ValueError):
        SourceLayout(769, 1, direct_bits=6)
    with pytest.raises(ValueError):
        CapacityContract(65536, 65536, state_word_bytes=3)


def test_compact_state_requires_streamed_final_fp32_output():
    source = SourceLayout(768, 500, packet_lengths=(64,) * 500)
    fp32 = plan(source, CapacityContract(2 << 20, 1 << 20))
    fp16 = plan(source, CapacityContract(2 << 20, 1 << 20, state_word_bytes=2))
    assert fp16["cohort_count"] < fp32["cohort_count"]
    assert fp16["raw_feedback_bytes"] * 2 == fp32["raw_feedback_bytes"]
    assert fp16["final_fp32_output_bytes"] == fp32["final_fp32_output_bytes"]
    assert fp16["final_fp32_output_bytes"] > 1 << 20
