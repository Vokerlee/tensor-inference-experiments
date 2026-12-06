from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_post_affine_control import zero_point_rows
from post_affine_control import encode


def test_independent_scalar_zero_point_replay_across_four_scales():
    generator = np.random.default_rng(216)
    checked = 0
    for scale in (0, 1e-10, 1, 1e10):
        values = generator.standard_normal(
            (16, 64, 256), dtype=np.float32
        ) * np.float32(scale)
        codes, steps, centers, _ = zero_point_rows(values)
        encoded = encode(values, mode="zero-point8")
        for actual, expected in (
            (codes, encoded.codes),
            (steps, encoded.steps),
            (centers, encoded.centers),
        ):
            np.testing.assert_array_equal(actual, expected)
        checked += values.size
    assert checked == 1048576
