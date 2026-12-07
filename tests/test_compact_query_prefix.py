from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_shared_refinement import prepare
from probe_compact_shared_queries import prefix_work


def test_fourth_candidate_must_prevent_premature_coarse_lock():
    values = np.array([0] + [251] * 127 + [260] * 127 + [510], np.float32).reshape(
        1, 1, 256
    )
    source = prepare(values)
    assert not source.selection.refined.any()
    assert prefix_work(source, 64)["fully_rejected_rows"] == 0


def test_source_order_changes_stop_boundary_without_changing_final_rejection():
    clustered = np.tile(np.array([0, 170, 340, 510], np.float32), 64)
    front = clustered.reshape(1, 1, 256)
    # The same multiset keeps the coarse-derived center viable for two beats.
    back = np.repeat(np.array([170, 340, 0, 510], np.float32), 64).reshape(1, 1, 256)
    np.testing.assert_array_equal(np.sort(front.ravel()), np.sort(back.ravel()))
    first = prefix_work(prepare(front), 64)
    second = prefix_work(prepare(back), 64)
    assert first["fully_rejected_rows"] == second["fully_rejected_rows"] == 1
    assert first["fine_only_values_avoided"] == 192
    assert second["fine_only_values_avoided"] == 64
