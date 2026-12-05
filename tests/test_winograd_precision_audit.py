import copy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_winograd_precision_control import replay, verify_metric, verify_summaries
from probe_spatial_digit_quality import error_record
from probe_winograd_precision_control import summarize
from winograd_precision_control import coefficients, evaluate


def fixture(activation=9, weight=8):
    rng = np.random.default_rng(2026)
    bf16 = (
        lambda shape: torch.from_numpy(rng.standard_normal(shape).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    patches = bf16((2, 257, 6, 6))
    weights = bf16((129, 257, 3, 3))
    bias = np.linspace(-1, 1, 129, dtype=np.float32)
    source, kernel = coefficients(patches, weights)
    arrays, groups = evaluate(
        source, kernel, bias, activation_bits=activation, weight_bits=weight
    )
    key = f"a{activation}w{weight}"
    saved = {key + "_" + name: value for name, value in arrays.items()}
    reference = arrays["output"].astype(np.float64) + 0.125
    metric, error = error_record(arrays["output"], reference)
    saved[key + "_region_squared_error"] = error
    case = dict(
        key=key,
        activation_bits=activation,
        weight_bits=weight,
        groups=groups,
        metrics=metric,
    )
    return patches, weights, bias, case, saved, reference


@pytest.mark.parametrize("activation,weight", [(8, 8), (9, 8), (10, 8), (8, 9), (9, 9)])
def test_independent_replay_covers_partial_groups_and_output_panels(activation, weight):
    patches, weights, bias, case, saved, reference = fixture(activation, weight)
    output, checked = replay(patches, weights, bias, case, saved)
    assert checked == 2 * 16 * 8 * 129
    verify_metric(output, reference, case, saved)


@pytest.mark.parametrize(
    "damage", ["output", "step", "codes", "count", "panel", "metric"]
)
def test_independent_replay_rejects_damaged_evidence(damage):
    patches, weights, bias, case, saved, reference = fixture()
    if damage == "output":
        saved["a9w8_output"][0, 0, 0, 0] += 1
    elif damage == "step":
        saved["a9w8_source_steps"][0, 0, 0] *= 2
    elif damage == "codes":
        case["groups"][0]["source_codes"]["sha256"] = "0" * 64
    elif damage == "count":
        case["groups"][0]["issued_vectors"] += 1
    elif damage == "panel":
        case["groups"][0]["panels"][0]["digit_pair_vectors"][0][0] += 1
    else:
        case["metrics"]["relative_l2"] *= 2
    with pytest.raises(AssertionError):
        output, _ = replay(patches, weights, bias, case, saved)
        verify_metric(output, reference, case, saved)


def test_summary_pools_squared_errors_and_rejects_relabelled_frontiers():
    rows = []
    for index, energy in enumerate([1.0, 99.0]):
        cases = []
        for a, w in [(8, 8), (9, 8), (10, 8), (8, 9), (9, 9)]:
            cases.append(
                dict(
                    activation_bits=a,
                    weight_bits=w,
                    metrics=dict(
                        sum_squared_error=1.0, reference_squared_energy=energy
                    ),
                    groups=[
                        dict(
                            issued_vectors=3,
                            dense_one_digit_vectors=4,
                            prepared_digit_bank_bytes=32768,
                        )
                    ],
                )
            )
        rows.append(
            dict(
                capture=0,
                cases=cases,
                regional_linear8_metrics=dict(sum_squared_error=2.0),
            )
        )
    report = dict(operators=rows, inputs=summarize(rows))
    verify_summaries(report)
    assert report["inputs"][0]["relative_l2"] == np.sqrt(0.02)
    damaged = copy.deepcopy(report)
    damaged["inputs"][0]["issued_vectors"] -= 1
    with pytest.raises(AssertionError):
        verify_summaries(damaged)
    # Builtin sum in the pinned Python3.12 environment uses compensated float
    # summation. Independent sequential += would falsely reject this report.
    rows.append(copy.deepcopy(rows[1]))
    for index, row in enumerate(rows):
        for case in row["cases"]:
            case["metrics"]["sum_squared_error"] = 1e16 if index == 0 else 1.0
    report = dict(operators=rows, inputs=summarize(rows))
    assert report["inputs"][0]["sum_squared_error"] == 1e16 + 2
    verify_summaries(report)
