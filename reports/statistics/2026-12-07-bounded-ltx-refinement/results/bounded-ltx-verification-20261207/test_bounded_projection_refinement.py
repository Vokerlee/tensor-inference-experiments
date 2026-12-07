from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bounded_projection_refinement import POLICIES, prepare_source, product, weight_bank


def test_signed_unsigned_same_values_and_every_integer_product_matches_dense():
    values = np.zeros((3, 256), np.float32)
    values[0, :] = np.linspace(-255, 0, 256, dtype=np.float32)
    values[1, :] = np.arange(256, dtype=np.float32)
    values[2, 0] = 255
    source = prepare_source(values)[0]
    native = (
        np.random.default_rng(42).integers(-127, 128, (128, 256)).astype(np.float32)
    )
    weights, steps = weight_bank(native)
    measured = {}
    for policy in POLICIES:
        partial, integer, scaled, work = product(source, weights, steps, policy=policy)
        measured[policy] = (partial, integer, work)
        encoding = (
            source.coarse
            if policy.startswith("zero-point8")
            else (
                source.old
                if policy == "old-two-div-hybrid"
                else (
                    source.shared
                    if policy == "shared-affine-half-step-s4"
                    else source.uniform
                )
            )
        )
        centers = 0 if policy == "uniform-symmetric9" else encoding.centers[..., None]
        expected = (encoding.codes.astype(np.int64) + centers) @ weights.astype(
            np.int64
        )
        np.testing.assert_array_equal(integer, expected[0])
    for index in (0, 1):
        np.testing.assert_array_equal(
            measured["zero-point8"][index], measured["zero-point8-unsigned"][index]
        )
    assert (
        measured["zero-point8-unsigned"][2]["correction_vectors"]
        < measured["zero-point8"][2]["correction_vectors"]
    )
    assert source.shared.statistics["maximum_selected_high_magnitude"] == 2
