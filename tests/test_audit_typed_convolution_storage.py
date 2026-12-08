"""Reject hidden prefix/queue/tag allocations and preserve wide event sums."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_typed_convolution_storage import check_scenario, event_replay, inventory
from convolution_residency import Contract, Context
from typed_convolution_storage import ServiceStorage


def example():
    layout = dict(input_geometry="complex46", format="fp16")
    layer = dict(channels=1, outputs=1, regions=3, context_count=46)
    contract = asdict(Contract(1 << 20, 100000))
    argument = dict(
        source_code_bytes=35328,
        source_scale_bytes=320,
        source_support_bytes=192,
        source_row_directory_bytes=64,
        weight_cache_bytes=33344,
        encoder_workspace_bytes=262144,
    )
    result = dict(
        coordinate_owned_bytes=228,
        inverse_workspace_bytes=480,
        output_copy_bytes=192,
        raw_prefix_bytes=3072,
        state_version_reservation_bytes=896,
        prefix_tag_reservation_bytes=64,
        metadata_bytes=192,
        receiver_workspace_bytes=65536,
        fixed_return_queue_bytes=4096,
        inflight_state_register_reservation_bytes=4096,
        queue_descriptor_reservation_bytes=512,
    )
    row = dict(
        contract=contract,
        slots=1,
        cohort_regions=3,
        inventory=dict(
            argument=argument,
            result=result,
            weight_slot_bytes=33344,
            argument_peak_bytes=331392,
            result_peak_bytes=79364,
        ),
    )
    return layout, layer, row, asdict(ServiceStorage())


def test_hand_written_tail_panel_keeps_full_raw_vectors_and_all_reservations():
    layout, layer, row, service = example()
    assert check_scenario(layout, layer, row, service) == row["inventory"]


@pytest.mark.parametrize(
    "field",
    [
        "raw_prefix_bytes",
        "inflight_state_register_reservation_bytes",
        "queue_descriptor_reservation_bytes",
        "state_version_reservation_bytes",
        "inverse_workspace_bytes",
        "output_copy_bytes",
    ],
)
def test_dropped_result_storage_cannot_create_a_larger_cohort(field):
    layout, layer, row, service = example()
    row["inventory"]["result"][field] = 0
    row["inventory"]["result_peak_bytes"] = sum(row["inventory"]["result"].values())
    with pytest.raises(ValueError):
        check_scenario(layout, layer, row, service)


def test_nonmaximal_and_unsupported_claims_reject():
    layout, layer, row, service = example()
    row["cohort_regions"] = 2
    row["inventory"] = inventory(layout, 1, 1, 2, 1, row["contract"], service)
    with pytest.raises(ValueError):
        check_scenario(layout, layer, row, service)
    invalid = deepcopy(layout)
    invalid["format"] = "int8"
    with pytest.raises(ValueError):
        inventory(invalid, 1, 1, 3, 1, row["contract"], service)


def test_f2_row_counts_above255_cannot_overflow_in_event_audit():
    contexts = (
        Context(0, 0, 0, 128, 7, np.full(300, 4, np.uint8)),
        Context(0, 0, 1, 128, 7, np.zeros(300, np.uint8)),
    )
    result = event_replay(contexts, 100, 1, "lru")
    assert result["array_vectors"] == 1200
    assert result["valid_macs"] == 1200 * 128 * 7
    assert result["cohort_context_visits"] == 3
    assert result["pe_program_events"] == result["backing_fetch_events"] == 1
    assert result["pe_program_useful_code_bytes"] == 896


def test_a_cache_hit_does_not_remove_a_different_pe_weight_program():
    contexts = (
        Context(0, 0, 0, 128, 128, np.array([1, 0, 1], np.uint8)),
        Context(0, 0, 1, 128, 128, np.array([0, 1, 1], np.uint8)),
    )
    result = event_replay(contexts, 1, 2, "lru")
    assert result["pe_program_events"] == 4
    assert result["backing_fetch_events"] == 2
    assert result["pe_program_padded_code_bytes"] == 4 * 32768
    assert result["backing_fill_padded_slot_bytes"] == 2 * 33344
