import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bounded_projection_refinement import POLICIES, prepare_source
from probe_bounded_ltx_refinement import evaluate_panel


def test_two_group_panel_keeps_dense_reference_and_unsigned_baseline_exact():
    rng = np.random.default_rng(42)
    source = rng.integers(-32, 33, (4, 512)).astype(np.float32) / 8
    weight = rng.integers(-16, 17, (128, 512)).astype(np.float32) / 8
    bias = rng.integers(-8, 9, 128).astype(np.float32) / 8
    state = dict(
        source=source,
        groups=prepare_source(source),
        reference=np.empty((4, 128), np.float64),
        raw=np.empty((4, 128), np.float32),
        outputs={n: np.empty((4, 128), np.float32) for n in POLICIES},
        work={n: {} for n in POLICIES},
        hashes={
            n: {
                k: hashlib.sha256()
                for k in ("integer", "source_scaled", "weight_scaled")
            }
            for n in POLICIES
        },
        checked_integer_words={n: 0 for n in POLICIES},
    )
    evaluate_panel(state, weight, bias, 0, None)
    expected = np.stack(
        [
            np.sum(weight.astype(np.float64) * row.astype(np.float64)[None], axis=1)
            + bias.astype(np.float64)
            for row in source
        ]
    )
    np.testing.assert_array_equal(state["reference"], expected)
    np.testing.assert_array_equal(state["raw"], expected.astype(np.float32))
    np.testing.assert_array_equal(
        state["outputs"]["zero-point8"], state["outputs"]["zero-point8-unsigned"]
    )
    assert all(v == 1024 for v in state["checked_integer_words"].values())
    assert state["work"]["uniform-symmetric9"]["matrix_high_vectors"] > 0
