"""Exhaustive geometry admission, physical lanes and rejection of free costs."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_joint_column_storage import check, footprint as independent
from convolution_residency import Contract
from joint_column_storage import JointColumnContract


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("engines", [1, 4, 8])
@pytest.mark.parametrize("outputs", [7, 129])
@pytest.mark.parametrize(
    "layout", ["packed-column", "ordered-column", "ordered-column-rows"]
)
def test_joint_plan_matches_independent_inventory_and_exhaustive_cuts(
    format, engines, outputs, layout
):
    config = JointColumnContract(
        format=format, row_engines=engines, inverse_layout=layout
    )
    plan = config.plan(channels=257, outputs=outputs, regions=128)
    assert check(plan) == plan["inventory"]
    fitting = []
    for r in range(1, 129):
        use = independent(asdict(config), 257, outputs, r)
        assert use == config.footprint(257, outputs, r)
        if (
            use["argument_peak_bytes"] <= 2097152
            and use["result_peak_bytes"] <= 2097152
        ):
            fitting.append(r)
    assert plan["regions_per_batch"] == max(fitting)
    result = plan["inventory"]["result"]
    assert (
        result["fixed_return_queue_bytes"]
        == result["inflight_state_register_reservation_bytes"]
        == 32 * 512
    )
    assert result["inverse_input_register_capacity_bytes"] == 512 * engines
    assert result["inverse_engine_control_reservation_bytes"] == 64 * engines


@pytest.mark.parametrize(
    "mutation", ["registers", "input", "control", "queue", "reason", "next"]
)
def test_omitted_register_queue_and_control_storage_rejects(mutation):
    plan = JointColumnContract().plan(channels=128, outputs=128, regions=1024)
    assert check(plan)
    changed = deepcopy(plan)
    key = {
        "registers": "inverse_workspace_bytes",
        "input": "inverse_input_register_capacity_bytes",
        "control": "inverse_engine_control_reservation_bytes",
        "queue": "fixed_return_queue_bytes",
    }.get(mutation)
    if key:
        changed["inventory"]["result"][key] -= 1
    elif mutation == "reason":
        changed["limit"] = "complete-coverage"
    else:
        changed["next_inventory"] = None
    with pytest.raises(ValueError):
        check(changed)


def test_complete_coverage_software_cap_and_infeasible_geometry_are_distinct():
    assert (
        JointColumnContract().plan(channels=32, outputs=7, regions=1)["limit"]
        == "complete-coverage"
    )
    capped = JointColumnContract(
        memory=Contract(16 << 20, 16 << 20, queue_vectors=32)
    ).plan(channels=32, outputs=7, regions=256)
    assert (
        capped["regions_per_batch"] == 128
        and capped["limit"] == "software-region-limit"
    )
    assert check(capped)
    with pytest.raises(ValueError):
        JointColumnContract(memory=Contract(1, 1)).plan(
            channels=32, outputs=7, regions=1
        )
    with pytest.raises(ValueError):
        JointColumnContract(row_engines=True)
