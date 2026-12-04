"""Known recurrent overflow/re-entry and exact traffic accounting."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_quad_accumulator import replay


def test_feedback_switches_without_relocation_and_preserves_add_order():
    scaled = np.zeros((4, 4, 128), dtype=np.float32)
    scaled[:, 0] = 1
    scaled[:, 1] = 1 << 24
    scaled[:, 2] = -(1 << 24)
    scaled[:, 3] = 2
    counts, arrays, hashes = replay(scaled, np.zeros((4, 4, 1), dtype=np.int32))
    # After adding 2**24, FP32 rounding loses the original one. Replacing
    # the FP32 additions with an exact integer sum would incorrectly give 3.
    assert (arrays["final_fp32"] == 2).all()
    assert arrays["written_words"].ravel().tolist() == [3, 4, 3, 3]
    assert arrays["read_words"].ravel().tolist() == [0, 3, 4, 3]
    assert counts["actual_feedback_data_words"] == 20
    assert counts["baseline_feedback_data_words"] == 24
    assert counts["feedback_control_records"] == 6
    assert counts["feedback_bytes_by_control_access"]["control16"] == 20 * 512 + 96
    assert counts["feedback_bytes_by_control_access"]["control512"] > 24 * 512
    assert counts["relocation_bytes"] == 0
    assert len(hashes) == 4


def test_nonbinary_grid_rejects_without_changing_reference():
    scaled = np.full((4, 3, 128), 0.1, dtype=np.float32)
    counts, arrays, _ = replay(scaled, np.zeros((4, 3, 1), dtype=np.int32))
    assert counts["intermediate_raw_quads"] == 2
    assert (arrays["written_words"] == 4).all()
    assert (
        counts["feedback_bytes_by_control_access"]["control16"]
        > counts["baseline_feedback_bytes"]
    )
