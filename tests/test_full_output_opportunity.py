"""Hand occupancy prices, source-law cancellation and byte-only row extraction."""

import io
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_full_output_moments import bf16_source, moment_arrays
from full_output_opportunity import evaluate, ideal_prefix_cost, prefix_service
from package_full_output_inputs import selected_npy_rows


def test_padding_can_hold_probe_channels_without_an_extra_candidate_panel():
    fit = prefix_service((1, 768, 192), 24)
    overflow = prefix_service((1, 768, 192), 96)
    assert fit["high_issues"] == 12 and fit["first_low_issues"] == 3
    assert fit["accepted_low_issues"] == 6 and overflow["accepted_low_issues"] == 9
    assert fit["accepted_low_panels"] == 2 and overflow["accepted_low_panels"] == 3


def test_known_accept_reject_cost_interval_retains_uncertain_region():
    regions = np.array([0, 1, 2], dtype=np.uint8)
    lower, upper = ideal_prefix_cost(regions, 0.001, (1, 768, 192), 24, 1)
    np.testing.assert_allclose(lower, [1.24925, 0.5, 0.5], rtol=0, atol=1e-14)
    np.testing.assert_allclose(upper, [1.25, 1.25, 0.50075], rtol=0, atol=1e-14)


def test_sana_reduction_tail_uses_twelve_low_and_twenty_three_high_groups():
    service = prefix_service((16, 2880, 1152), 24)
    assert service["high_issues"] == 3312 and service["cheap_issues"] == 1728
    assert service["first_low_issues"] == 192 and service["accepted_low_issues"] == 1920


def test_one_complete_n128_panel_leaves_no_strict_zero_overhead_gain():
    lower, _ = ideal_prefix_cost(np.array(2), 0.001, (1, 256, 128), 24, 1)
    assert lower == 1


@pytest.mark.parametrize("slots", [0, 128])
def test_probe_slot_limits_are_explicit(slots):
    with pytest.raises(ValueError):
        prefix_service((1, 256, 128), slots)


def test_known_cancelling_rne_error_does_not_imply_zero_sr_mse():
    source = np.zeros((1, 256), dtype=np.float32)
    source[0, :3] = [0.375, 0.875, 6]
    weight = np.zeros((192, 256))
    weight[0, :2] = [1, 3]
    x, words = bf16_source(source)
    metadata, arrays = evaluate(x, weight)
    independent, _ = moment_arrays(x, words, weight)
    assert metadata["selected_matrix_shape"] == [1, 256, 192]
    assert independent["rne_error_squared"][0, 0] == 0
    assert independent["exact_mean"][0, 0, 0] == 1.21875
    for name in independent:
        if name != "rne_error_squared":
            np.testing.assert_array_equal(arrays[name], independent[name])


def test_row_extractor_keeps_exact_payload_order_and_new_shape():
    raw = np.array([[1., 2.], [3., 4.], [5., 6.]], dtype="<f4")
    stream = io.BytesIO()
    np.save(stream, raw, allow_pickle=False)
    selected = selected_npy_rows(io.BytesIO(stream.getvalue()), [0, 2])
    restored = np.load(io.BytesIO(selected), allow_pickle=False)
    assert restored.shape == (2, 2) and restored.tobytes() == raw[[0, 2]].tobytes()


def test_row_extractor_rejects_noncanonical_order():
    stream = io.BytesIO()
    np.save(stream, np.zeros((3, 2), dtype="<f4"), allow_pickle=False)
    with pytest.raises(ValueError):
        selected_npy_rows(io.BytesIO(stream.getvalue()), [2, 0])
