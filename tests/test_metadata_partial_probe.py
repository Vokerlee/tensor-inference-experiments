from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from early_partial_probe import Probe
from probe_bounded_ltx_refinement import metrics


def run(values):
    probe = Probe((1, 128), bound_source="metadata")
    source = SimpleNamespace(
        steps=np.ones((1, 1), np.float32),
        centers=np.zeros((1, 1), np.int16),
        refined=np.zeros((1, 1), bool),
    )
    reference = np.zeros((1, 128), np.float32)
    for group, value in enumerate(values):
        weighted = np.full((1, 128), value, np.float32)
        reference = reference + weighted
        probe.before_product(
            0,
            group,
            len(values),
            source,
            np.ones((1, 256, 128), np.int8),
            np.ones(128, np.float32),
        )
        probe.consume(0, group, len(values), weighted, reference)
    probe.finish_panel(0, np.zeros(128, np.float32))
    return probe.finish(
        reference, reference, reference, np.ones_like(reference), metrics
    )


def test_metadata_replaces_old_raw_observer_and_pays_four_byte_headers():
    result = run([1, 1, 1])
    stats = result["statistics"]
    assert (
        result["status"] == "complete"
        and result["mode"] == "metadata-early-scaled-fp16"
    )
    assert stats["old_state_range_observed_values"] == 0
    assert stats["old_envelope_rows"] == 1
    assert stats["stored_vectors"] == 2
    assert (
        stats["feedback_metadata_write_bytes"]
        == stats["feedback_metadata_read_bytes"]
        == 8
    )
    assert (
        stats["encoded_exponent_observed_values"]
        == stats["encoded_magnitude_or_values"]
        == 256
    )


def test_actual_encoded_feedback_avoids_exponent_runaway():
    result = run([1] * 64)
    stats = result["statistics"]
    assert result["vs_fp32"]["sum_squared_error"] == 0
    assert max(r[4][0] for r in stats["header_records"]) == 1
    assert max(r[2][0] for r in stats["envelope_records"]) == 6
    assert stats["underflowed_nonzero_values"] == 0


def test_zero_payload_uses_zero_envelope_and_invalid_mode_rejected():
    result = run([0, 0, 1])
    assert all(r[2] == [-32768] for r in result["statistics"]["envelope_records"])
    assert result["vs_fp32"]["sum_squared_error"] == 0
    with pytest.raises(ValueError):
        Probe((1, 128), bound_source="unknown")
