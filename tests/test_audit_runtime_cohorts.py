"""Reject fabricated admission and plan/header coverage in actual native output."""

import gzip
import json
from pathlib import Path
import sys
from functools import partial

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from audit_coherent46_headers import audit
from coherent46_receiver import prepare, replay
from cpu_sana_axis_sharing import convolution
from joint_column_storage import JointColumnContract


def sample(path, mutation=None):
    config = JointColumnContract()
    headers = []
    _, work = convolution(
        torch.ones((1, 3, 20, 20), dtype=torch.bfloat16),
        np.ones((5, 3, 3, 3), np.float32),
        None,
        axis="row",
        mode="coherent46",
        precombine=False,
        regions_per_batch=16,
        region_planner=config.plan,
        prepare_policy=partial(prepare, weight_guard="sum-aware"),
        run_policy=partial(
            replay,
            source_guard="sum-aware",
            state_format="fp16",
            inverse_layout="ordered-column-rows",
        ),
        observe=headers.append,
    )
    assert len(headers) == 1 and len(headers[0]["locations_yx"]) == 25
    call = dict(
        layer="one",
        input_shape=[1, 3, 20, 20],
        output_shape=[1, 5, 20, 20],
        work=work,
        cohort_plan=headers[0]["cohort_plan"],
    )
    case = dict(
        case="coherent46-budget-fp16",
        status="complete",
        coherent46_guards=dict(source="sum-aware", weight="sum-aware"),
        coordinate_state_format="fp16",
        coordinate_inverse_layout="ordered-column-rows",
        consumer_execution_order="panel,column,K,orbit,piece,row",
        consumer_column_order=[0, 1, 2, 3, 5],
        inverse_region_order="one-row-at-a-time",
        cohort_contract=call["cohort_plan"]["settings"].copy(),
        calls=[call],
    )
    headers[0].update(case=case["case"], layer="one")
    if mutation == "case-contract":
        case["cohort_contract"]["row_engines"] += 1
    elif mutation == "wrong-geometry":
        call["cohort_plan"]["geometry"]["channels"] += 1
    elif mutation == "missing-plan":
        del headers[0]["cohort_plan"]
    elif mutation == "forged-cohort":
        call["cohort_plan"]["regions_per_batch"] = 129
    elif mutation == "hidden-registers":
        call["cohort_plan"]["inventory"]["result"][
            "inverse_input_register_capacity_bytes"
        ] = 0
    attachment = path / "headers.jsonl.gz"
    attachment.write_bytes(gzip.compress((json.dumps(headers[0]) + "\n").encode()))
    report = path / "report.json"
    report.write_text(
        json.dumps(
            dict(
                status="complete",
                settings=dict(regions_per_batch=16),
                cases=[case],
                headers=attachment.name,
                headers_sha256=digest(attachment),
            )
        )
    )
    return report


def test_native_larger_cohort_has_independently_verified_coverage_and_costs(tmp_path):
    result = audit(sample(tmp_path))
    assert result["cases"]["coherent46-budget-fp16"]["totals"]["array_vectors"] > 0


@pytest.mark.parametrize(
    "mutation",
    [
        "case-contract",
        "wrong-geometry",
        "missing-plan",
        "forged-cohort",
        "hidden-registers",
    ],
)
def test_false_runtime_plans_cannot_pass_native_header_audit(tmp_path, mutation):
    with pytest.raises(ValueError):
        audit(sample(tmp_path, mutation))
