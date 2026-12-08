from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from probe_axis_scaled_receiver import replay
from raw_winograd_frontends import transform
from raw_winograd_receiver import evaluate
from winograd_precision_control import coefficients


@pytest.mark.parametrize("axis", ["column", "row"])
def test_native_full_signed_receiver_matches_independent_axis_reference_with_tails(
    axis,
):
    rng = np.random.default_rng(815)
    patches = (
        torch.from_numpy(rng.standard_normal((1, 3, 6, 6), dtype=np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weights = rng.standard_normal((5, 3, 3, 3), dtype=np.float32)
    bias = rng.standard_normal(5, dtype=np.float32)
    values = transform(patches, "fp32-horizontal").values
    _, kernel = coefficients(patches, weights)
    baseline, groups, _ = evaluate(values, kernel, bias)
    previous = dict(
        frontends=[
            dict(
                key="fp32-horizontal",
                source_transform_identity=array_identity(values),
                groups=groups,
            )
        ],
        cases=[
            dict(
                key="fp32-horizontal/scatter",
                output_identity=array_identity(baseline["scatter"]),
            )
        ],
    )
    outputs, work, _ = replay(patches, weights, bias, previous, axis=axis)
    assert work["coordinate"]["independent_axis_reference_exact"]
    assert all(
        v.shape == (1, 5, 4, 4) and np.isfinite(v).all() for v in outputs.values()
    )
    assert all(v["policy_matrix_products"] == 0 for v in work.values())
    if axis == "column":
        np.testing.assert_array_equal(
            outputs["coordinate"].view(np.uint32), baseline["scatter"].view(np.uint32)
        )
