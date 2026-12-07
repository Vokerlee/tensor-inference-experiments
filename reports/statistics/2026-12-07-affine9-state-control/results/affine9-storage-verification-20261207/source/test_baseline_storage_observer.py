import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_bounded_ltx_refinement import MODES, direct_sources, panel
from partial_storage_probe import Probe
from probe_bounded_ltx_refinement import metrics


def observed():
    x = np.arange(4 * 512, dtype=np.float32).reshape(4, 512) / 128
    return dict(
        x=x,
        reference=np.empty((4, 128), np.float64),
        raw=np.empty((4, 128), np.float32),
        groups=[direct_sources(x[None, :, g * 256 : (g + 1) * 256]) for g in range(2)],
        outputs={m: np.empty((4, 128), np.float32) for m in MODES},
        hashes={
            m: {
                k: hashlib.sha256()
                for k in ("integer", "source_scaled", "weight_scaled")
            }
            for m in MODES
        },
        work={
            m: dict(
                low_vectors=0,
                high_vectors=0,
                sparse_steps=0,
                offset_vectors=0,
                maximum_sparse_coefficient=0,
            )
            for m in MODES
        },
        integer_words=0,
    )


def test_source_baseline_observer_preserves_every_original_product_and_output():
    weight = np.full((128, 512), 0.03, np.float32)
    bias = np.zeros(128, np.float32)
    original = observed()
    watched = observed()
    p = Probe((4, 128))
    panel(original, weight, bias, 0, None)
    panel(watched, weight, bias, 0, None, observers={"uniform-affine9-unsigned": p})
    for mode in MODES:
        np.testing.assert_array_equal(
            original["outputs"][mode].view(np.uint32),
            watched["outputs"][mode].view(np.uint32),
        )
        assert {k: h.hexdigest() for k, h in original["hashes"][mode].items()} == {
            k: h.hexdigest() for k, h in watched["hashes"][mode].items()
        }
    assert (
        original["work"] == watched["work"]
        and original["integer_words"] == watched["integer_words"]
    )
    baseline = watched["outputs"]["uniform-affine9-unsigned"]
    cases = p.finish(
        baseline, watched["reference"], baseline, np.ones_like(baseline), metrics
    )
    assert (
        next(c for c in cases if c["mode"] == "fp32")["vs_fp32"]["sum_squared_error"]
        == 0
    )
    assert (
        next(c for c in cases if c["mode"] == "fp16")["statistics"][
            "feedback_payload_write_bytes"
        ]
        == 1024
    )


def test_observer_cannot_modify_shared_weighted_product():
    class Mutating:
        def consume(self, first, g, groups, value, reference):
            value[0, 0] = 0

    with pytest.raises(ValueError, match="read-only"):
        panel(
            observed(),
            np.ones((128, 512), np.float32),
            np.zeros(128, np.float32),
            0,
            None,
            observers={"uniform-affine9-unsigned": Mutating()},
        )


def test_unknown_source_policy_is_rejected_before_products():
    with pytest.raises(ValueError, match="declared"):
        panel(
            observed(),
            np.ones((128, 512), np.float32),
            np.zeros(128, np.float32),
            0,
            None,
            observers={"unknown": object()},
        )
