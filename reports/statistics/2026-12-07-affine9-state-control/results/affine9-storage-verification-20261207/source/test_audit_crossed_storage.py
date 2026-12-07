import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_bounded_ltx_refinement import MODES, direct_sources, panel
from audit_crossed_storage import replay_panel
from bounded_projection_refinement import prepare_source
from partial_storage_audit import Audit
from partial_storage_probe import Probe
from probe_bounded_ltx_refinement import metrics


@pytest.mark.parametrize(
    "policy", ["uniform-affine9-unsigned", "shared-affine-half-step-s4"]
)
def test_original_sparse_kernels_independently_reproduce_dense_storage_controls(policy):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 512)).astype(np.float32)
    weight = rng.normal(size=(128, 512)).astype(np.float32) / 32
    bias = rng.normal(size=128).astype(np.float32) / 64
    dense = dict(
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
    probe = Probe((4, 128))
    panel(dense, weight, bias, 0, None, observers={policy: probe})
    baseline = dense["outputs"][policy]
    gate = np.ones_like(baseline)
    expected = probe.finish(baseline, dense["reference"], baseline, gate, metrics)
    audit = Audit(expected, baseline.shape)
    hashes = {
        k: hashlib.sha256() for k in ("integer", "source_scaled", "weight_scaled")
    }
    output, reference, words = replay_panel(
        x, prepare_source(x, affine9=True), weight, bias, 0, policy, audit, hashes, {}
    )
    np.testing.assert_array_equal(output.view(np.uint32), baseline.view(np.uint32))
    assert words == 1024
    assert {k: h.hexdigest() for k, h in hashes.items()} == {
        k: h.hexdigest() for k, h in dense["hashes"][policy].items()
    }
    verified = audit.finish(output, reference, baseline, gate)
    assert verified["output_words_checked"] == 2048
    assert not verified["unsupported_modes"]
