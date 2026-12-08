from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from axis_batch_receiver import MODES, prepare, replay
from probe_axis_scaled_receiver import replay as vector_replay
from raw_winograd_frontends import transform
from raw_winograd_receiver import evaluate
from supported_axis_scatter import SupportedAxisScatter
from winograd_precision_control import coefficients


@pytest.mark.parametrize("axis", ["row", "column"])
@pytest.mark.parametrize("channels,outputs", [(3, 5), (256, 128), (257, 129)])
@pytest.mark.parametrize("precombine", [False, True])
def test_cpu_int8_batch_matches_old_vector_oracles_with_k_n_tails(
    axis, channels, outputs, precombine
):
    rng = np.random.default_rng(411)
    patches = (
        torch.from_numpy(rng.standard_normal((1, channels, 6, 6), dtype=np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weight = rng.standard_normal((outputs, channels, 3, 3), dtype=np.float32)
    bias = rng.standard_normal(outputs, dtype=np.float32)
    values = transform(patches, "fp32-horizontal").values
    _, kernel = coefficients(patches, weight)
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
    factory = (
        {}
        if not precombine
        else dict(
            receiver_factory=lambda **shape: SupportedAxisScatter(
                **shape, precombine=True
            )
        )
    )
    expected, work, _ = vector_replay(
        patches, weight, bias, previous, axis=axis, **factory
    )
    prepared = {
        shared: prepare(weight, bias, axis=axis, shared_weights=shared)
        for shared in (False, True)
    }
    for mode in (m for m in MODES if not m.startswith("fixed")):
        actual = replay(
            patches, prepared[mode != "coordinate"], mode=mode, precombine=precombine
        )
        key = mode.replace("axis", axis)
        np.testing.assert_array_equal(
            actual.output.view(np.uint32), expected[key].view(np.uint32)
        )
        assert actual.work["issued_vectors"] == work[key]["issued_native_int8_vectors"]
        for field, target in (
            ("source_scale_scalar_multiplies", "modeled_source_scale_multiplies"),
            (
                "weight_scale_scalar_multiplies",
                "modeled_weight_or_retirement_multiplies",
            ),
        ):
            assert actual.work[target] == sum(p[field] for p in work[key]["panels"])


def test_mismatched_prepared_grouping_rejects_before_products():
    prepared = prepare(
        np.ones((3, 3, 3, 3), np.float32), axis="row", shared_weights=False
    )
    with pytest.raises(ValueError):
        replay(np.ones((1, 3, 6, 6), np.float32), prepared, mode="range2.0")
