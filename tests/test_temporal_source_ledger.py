"""Producer headers, odd packing and N-independent observations are audited."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from temporal_source_ledger import audit_case, expected_counts


@pytest.mark.parametrize("corrupt", ["producer_header_bytes", "source_cell_groups_observed", "source_values_max_observed"])
def test_producer_payload_counts_global_odd_header_pairs_and_no_per_n_reobservation(corrupt):
    original = {"layer": "conv", "temporal_candidate": True, "input_shape": [1, 48, 3, 3, 5],
                "cache_shape": None, "output_shape": [1, 256, 3, 3, 5]}
    settings = {"source_codec": "continuation9", "source_header_format": "class12", "source_placement": "producer",
                "k_order": "tap-major", "headroom_minimum": 7, "zero_aware": True, "force_direct": False,
                "producer_maximum_group": 256}
    expected = expected_counts(original, settings)
    assert expected["producer_header_bytes"] == 789  #525 twelve-bit cells, odd final pair
    row = {**original, **expected, "K": 256, "N": 128, "force_direct": False,
           "activation_bits": 8,
           "reference_zero_products_not_elided": False, "source_codec": "continuation9",
           "source_header_format": "class12", "source_encoding_placement": "producer", "k_order": "tap-major",
           "fast_rows_k_n_groups": 30, "direct_rows_k_n_groups": 90, "integer_partial_vectors": 400,
           "selected_precision_row_k_n_groups": {"8-direct": 90, "8-fast": 0, "7-fast": 30, "6-fast": 0}}
    report, case, capture = {"settings": settings}, {"calls": [row]}, {"calls": [original]}
    audit_case(report, case, capture)
    row[corrupt] *= 2
    with pytest.raises(ValueError, match="source ledger mismatch"):
        audit_case(report, case, capture)


def test_stronger_raw_range_baseline_keeps_candidate_work_but_shares_observation():
    original = {"input_shape": [1, 48, 3, 3, 5], "output_shape": [1, 256, 3, 3, 5]}
    settings = {"headroom_minimum": 7}
    repeated = expected_counts(original, settings)
    shared = expected_counts(original, {**settings, "share_source_ranges": True})
    assert repeated["receiver_raw_groups_quantized"] == shared["receiver_raw_groups_quantized"] == 330
    assert shared["activation_groups_observed"] == 210
    assert repeated["activation_groups_observed"] == 330


def test_header_recode_counts_n_windows_but_source_plan_is_shared():
    native = {"input_shape": [1, 48, 3, 3, 5], "output_shape": [1, 129, 3, 3, 5]}
    settings = {"source_codec": "continuation9", "source_header_format": "class12",
                "source_placement": "producer", "k_order": "tap-major", "header_source_spread": 1,
                "producer_maximum_group": 256}
    counts = expected_counts(native, settings)
    # Thirty row/K groups: four paired frames for each of two N windows,
    # plus three singleton frames encoded once and reused across N.
    assert counts["receiver_groups_from_headers"] == 30 * (4 * 2 + 3)
    assert counts["source_header_plan_groups"] == 30
    assert counts["receiver_raw_groups_quantized"] == 0
    with pytest.raises(ValueError, match="channel group"):
        expected_counts(native, {**settings, "producer_maximum_group": 192})


def test_hybrid_algorithm_counts_do_not_confuse_original_precision_fallback_with_direct_execution():
    original = {"layer": "conv", "temporal_candidate": True, "input_shape": [1, 16, 3, 2, 3],
                "cache_shape": None, "output_shape": [1, 128, 3, 2, 3]}
    settings = {"temporal_algorithm": "hybrid", "source_codec": "bf16", "source_header_format": "bf16",
                "source_placement": "window", "k_order": "tap-major", "headroom_minimum": 7,
                "zero_aware": True, "force_direct": False, "share_source_ranges": True}
    row = {**original, **expected_counts(original, settings), "K": 256, "N": 128,
           "temporal_algorithm": "hybrid", "activation_bits": 8, "force_direct": False,
           "reference_zero_products_not_elided": False, "k_order": "tap-major",
           "fast_rows_k_n_groups": 5, "direct_rows_k_n_groups": 7, "integer_partial_vectors": 45,
           "selected_precision_row_k_n_groups": {"8-direct": 9, "8-fast": 0, "7-fast": 3, "6-fast": 0},
           "algorithm_row_k_n_groups": {"four": 3, "five": 2, "direct": 7},
           "direct_equal_code_reuse": True, "direct_reuse_partial_vectors": 50}
    audit_case({"settings": settings}, {"calls": [row]}, {"calls": [original]})
    row["algorithm_row_k_n_groups"]["four"] = 4
    with pytest.raises(ValueError, match="hybrid precision/algorithm"):
        audit_case({"settings": settings}, {"calls": [row]}, {"calls": [original]})


def test_five_setup_budget_requires_actual_saving_above_each_selected_plane_cost():
    original = {"layer": "conv", "temporal_candidate": True, "input_shape": [1, 16, 3, 2, 3],
                "cache_shape": None, "output_shape": [1, 128, 3, 2, 3]}
    settings = {"temporal_algorithm": "two-tap", "source_codec": "bf16", "source_header_format": "bf16",
                "source_placement": "window", "k_order": "tap-major", "zero_aware": True,
                "force_direct": False, "five_setup_budget_vectors": 1, "tile_batch": 4}
    row = {**original, **expected_counts(original, settings), "K": 256, "N": 128,
           "temporal_algorithm": "two-tap", "activation_bits": 8, "force_direct": False,
           "reference_zero_products_not_elided": False, "k_order": "tap-major",
           "fast_rows_k_n_groups": 3, "direct_rows_k_n_groups": 9, "integer_partial_vectors": 47,
           "direct_equal_code_reuse": True, "direct_reuse_partial_vectors": 50,
           "five_setup_budget_vectors": 1, "selected_shared_weight_planes": 1,
           "setup_rejected_k_n_groups": 1, "candidate_saved_vectors_before_setup": 4}
    audit_case({"settings": settings}, {"case": "a8-w7", "calls": [row]}, {"calls": [original]})
    row["selected_shared_weight_planes"] = 2
    with pytest.raises(ValueError, match="setup saving"):
        audit_case({"settings": settings}, {"case": "a8-w7", "calls": [row]}, {"calls": [original]})


def test_native_receiver_index_capacity_is_padded_once_and_shared_across_candidates_and_n():
    original = {"input_shape": [1, 48, 3, 3, 5], "output_shape": [1, 256, 3, 3, 5]}
    settings = {"source_codec": "continuation9", "source_header_format": "class12", "source_placement": "producer",
                "k_order": "tap-major", "headroom_minimum": 7, "producer_maximum_group": 256,
                "source_receiver_backend": "engine"}
    # Seven requested source frames, fifteen output positions, K padded from432
    # to512, and16 values per cell. The index map is shared by A8/A7 and N windows.
    assert expected_counts(original, settings)["receiver_cell_index_bytes_materialized"] == 7 * 15 * 32 * 8
    with pytest.raises(ValueError, match="native receiving"):
        expected_counts(original, {**settings, "source_codec": "bf16"})
