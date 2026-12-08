"""Runtime geometry, larger cohorts, tails and restoration without model copies."""

from functools import partial
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent46_receiver import prepare, replay
from cpu_sana_axis_sharing import convolution, modified
from joint_column_storage import JointColumnContract


def test_geometry_planning_exceeds_old_batch_limit_without_changing_words():
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(7)
    values = torch.randn((1, 32, 20, 20), generator=generator).bfloat16()
    weight = torch.randn((7, 32, 3, 3), generator=generator).bfloat16().float().numpy()
    bias = np.zeros(7, np.float32)
    options = dict(
        axis="row",
        mode="coherent46",
        precombine=False,
        regions_per_batch=16,
        prepare_policy=partial(prepare, weight_guard="sum-aware"),
        run_policy=partial(
            replay,
            source_guard="sum-aware",
            state_format="fp16",
            inverse_layout="ordered-column-rows",
        ),
    )
    baseline, old_work = convolution(values, weight, bias, **options)
    batches, planned = [], []

    def planner(**geometry):
        planned.append(geometry)
        return JointColumnContract().plan(**geometry)

    actual, work = convolution(
        values, weight, bias, region_planner=planner, observe=batches.append, **options
    )
    np.testing.assert_array_equal(
        actual.float().numpy().view(np.uint32), baseline.float().numpy().view(np.uint32)
    )
    assert planned == [dict(channels=32, outputs=7, regions=25)]
    assert len(batches) == 1 and len(batches[0]["locations_yx"]) == 25
    assert batches[0]["cohort_plan"]["regions_per_batch"] == 25
    assert work["issued_vectors"] == old_work["issued_vectors"]


def test_modified_adapter_records_plan_and_restores_forward():
    decoder = torch.nn.Sequential(torch.nn.Conv2d(3, 5, 3, padding=1).bfloat16())
    original, records = decoder[0].forward, []
    with modified(
        decoder,
        ["0"],
        records,
        axis="row",
        mode="coherent46",
        precombine=False,
        prepare_policy=prepare,
        run_policy=partial(
            replay, state_format="fp16", inverse_layout="ordered-column-rows"
        ),
        region_planner=JointColumnContract().plan,
    ):
        decoder(torch.ones((1, 3, 8, 8), dtype=torch.bfloat16))
    assert decoder[0].forward == original
    assert records[0]["cohort_plan"]["geometry"] == dict(
        channels=3, outputs=5, regions=4
    )


@pytest.mark.parametrize(
    "kind", ["not-callable", "wrong-geometry", "too-large", "boolean", "no-fit"]
)
def test_invalid_plans_fail_before_weight_preparation(kind):
    def prepare_fail(*args, **kwargs):
        raise AssertionError("weights prepared before rejecting the plan")

    def planner(**geometry):
        if kind == "no-fit":
            raise ValueError("no admitted region")
        return dict(
            geometry={} if kind == "wrong-geometry" else geometry,
            regions_per_batch=True if kind == "boolean" else 129,
        )

    with pytest.raises(ValueError):
        convolution(
            torch.ones((1, 3, 4, 4), dtype=torch.bfloat16),
            np.ones((5, 3, 3, 3), np.float32),
            None,
            axis="row",
            mode="coherent46",
            precombine=False,
            regions_per_batch=16,
            region_planner=0 if kind == "not-callable" else planner,
            prepare_policy=prepare_fail,
        )
