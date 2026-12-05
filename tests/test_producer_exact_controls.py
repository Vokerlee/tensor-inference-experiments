from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_exact_controls import same_code_controls
from producer_exact_winograd import evaluate, prepare_source


def test_matched_controls_share_weights_and_exact_source_matches_float_without_loss():
    rng = np.random.default_rng(42)
    patches = rng.normal(size=(2, 512, 6, 6)).astype(np.float32)
    weights = rng.normal(size=(3, 512, 3, 3)).astype(np.float32)
    source = prepare_source(patches)
    controls, right = same_code_controls(source, weights, None)
    actual, groups = evaluate(source, right, None)
    assert source.statistics["source_values_changed_by_alignment"] == 0
    np.testing.assert_array_equal(actual, controls["producer-float"]["output"])
    np.testing.assert_array_equal(actual, controls["exact-producer-trim"]["output"])
    np.testing.assert_array_equal(
        actual, controls["producer-float-exactpack"]["output"]
    )
    np.testing.assert_array_equal(
        controls["exact-producer-trim"]["source_exponent_values"],
        controls["producer-float-exactpack"]["source_exponent_values"],
    )
    assert controls["producer-float"]["validation_only"]
    assert not controls["producer-requant8"]["validation_only"]
    for control in controls.values():
        assert len(control["groups"]) == 2
        for expected, record in zip(groups, control["groups"]):
            assert record["weight_codes"] == expected["weight_codes"]
            assert record["weight_steps"] == expected["weight_steps"]
    assert all(
        g["digit_pair_vectors"][1] == [0, 0]
        for g in controls["producer-requant8"]["groups"]
    )
    assert all(
        g["digit_pair_vectors"][1] == [0, 0]
        for g in controls["producer-float-post8"]["groups"]
    )


def test_allzero_tail_control_preserves_bias_and_skips_actual_dot_terms():
    source = prepare_source(np.zeros((1, 257, 6, 6), np.float32))
    weights = np.ones((129, 257, 3, 3), np.float32)
    bias = np.arange(129, dtype=np.float32)
    controls, right = same_code_controls(source, weights, bias)
    expected = np.broadcast_to(bias[None, :, None, None], (1, 129, 4, 4))
    for control in controls.values():
        np.testing.assert_array_equal(control["output"], expected)
        if not control["validation_only"]:
            assert not any(g["issued_vectors"] for g in control["groups"])
