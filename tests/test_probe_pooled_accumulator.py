"""Recurrent exact fallback through both memory tiers, including no-fast slots."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_pooled_accumulator import replay
from probe_quad_accumulator import replay as fixed_replay


def test_actual_recurrence_preserves_rounding_with_slow_fallback():
    scaled = np.zeros((4, 4, 128), dtype=np.float32)
    scaled[:, 0] = 1
    scaled[:, 1] = 1 << 24
    scaled[:, 2] = -(1 << 24)
    scaled[:, 3] = 2
    counts, expected, hashes = fixed_replay(scaled, np.zeros((4, 4, 1), np.int32))
    reference = dict(prefix_sha256=hashes, **counts)
    result, arrays = replay(scaled, reference, expected, fast_slots=0)
    assert (arrays["final_fp32"] == 2).all()
    assert result["feedback_secondary_words"] == 2
    assert result["nonterminal_peak_secondary_exceptions"] == 1
    assert result["allocations"] == result["frees"] == 1
    assert result["feedback_data_bytes"] == counts["actual_feedback_data_words"] * 512


def test_all_raw_uses_secondary_slots_instead_of_losing_values():
    scaled = np.full((4, 3, 384), 0.1, dtype=np.float32)
    counts, expected, hashes = fixed_replay(scaled, np.zeros((4, 3, 3), np.int32))
    result, arrays = replay(
        scaled, dict(prefix_sha256=hashes, **counts), expected, fast_slots=1
    )
    assert result["nonterminal_peak_fast_exceptions"] == 1
    assert result["nonterminal_peak_secondary_exceptions"] == 2
    assert result["feedback_data_bytes"] == counts["baseline_feedback_bytes"]
    assert arrays["secondary_pool"].shape == (2, 128)
