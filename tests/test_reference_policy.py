"""Diagnostic replay must not silently misalign data, calls or policy values."""

from copy import deepcopy
import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reference_policy import ReferencePolicy


@pytest.fixture
def reference(tmp_path):
    mask = np.array([True, False, True, False, False])
    path = tmp_path / "reference.npz"
    np.savez_compressed(
        path,
        selected_sfc46=mask,
        estimated_f2=np.ones(5, np.float32),
        estimated_sfc46=np.where(mask, 0.5, 2).astype(np.float32),
    )
    row = dict(
        layer="conv",
        input_index=0,
        input_shape=[1, 256, 4, 20],
        output_shape=[1, 128, 4, 20],
        regions=5,
        decisions=path.name,
        decisions_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    return (
        dict(
            case="auto-r1-ipot8-r12-shared-bank",
            status="complete",
            mode="auto",
            margin=1,
            calls=[row],
        ),
        tmp_path,
        mask,
    )


def test_repartitioned_current_batches_replay_choices_and_measure_disagreements(
    reference,
):
    case, directory, mask = reference
    pool = ReferencePolicy(case, directory)
    call = pool.for_call("conv", [1, 256, 4, 20], 0)
    outputs = [call(torch.zeros(n, dtype=torch.bool)) for n in (2, 1, 2)]
    assert np.array_equal(torch.cat(outputs).numpy(), mask)
    evidence = call.finish([1, 128, 4, 20])
    assert evidence["regions_different_from_live_rule"] == 2
    assert pool.finish(case["calls"])["replayed_calls"] == 1
    with pytest.raises(ValueError):
        call(torch.zeros(1, dtype=torch.bool))


@pytest.mark.parametrize(
    "mutation", ["layer", "shape", "order", "hash", "path", "rule"]
)
def test_rejects_misaligned_or_changed_reference(reference, mutation):
    case, directory, _ = reference
    name, shape, index = "conv", [1, 256, 4, 20], 0
    if mutation == "layer":
        name = "other"
    elif mutation == "shape":
        shape[-1] += 1
    elif mutation == "order":
        index = 1
    elif mutation == "hash":
        case["calls"][0]["decisions_sha256"] = "0" * 64
    elif mutation == "path":
        case["calls"][0]["decisions"] = "../reference.npz"
    else:
        case["margin"] = 3
    pool = ReferencePolicy(case, directory)
    with pytest.raises(ValueError):
        pool.for_call(name, shape, index)


def test_rejects_partial_overrun_and_wrong_output(reference):
    case, directory, _ = reference
    pool = ReferencePolicy(case, directory)
    call = pool.for_call("conv", [1, 256, 4, 20], 0)
    call(torch.zeros(2, dtype=torch.bool))
    with pytest.raises(ValueError):
        call.finish([1, 128, 4, 20])
    with pytest.raises(ValueError):
        call(torch.zeros(4, dtype=torch.bool))
    call(torch.zeros(3, dtype=torch.bool))
    with pytest.raises(ValueError):
        call.finish([1, 127, 4, 20])
    call.finish([1, 128, 4, 20])
    wrong = deepcopy(case["calls"])
    wrong[0]["input_index"] = 1
    with pytest.raises(ValueError):
        pool.finish(wrong)


def test_rejects_unfinished_coverage_and_external_mutation(reference):
    case, directory, _ = reference
    pool = ReferencePolicy(case, directory)
    case["calls"][0]["layer"] = "mutated"
    call = pool.for_call("conv", [1, 256, 4, 20], 0)
    with pytest.raises(ValueError):
        pool.finish(case["calls"])
    with pytest.raises(ValueError):
        pool.for_call("conv", [1, 256, 4, 20], 0)
    with pytest.raises(ValueError):
        call(torch.zeros(5))


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "running"),
        ("mode", "f2"),
        ("case", "auto-streamed-inverse"),
        ("inverse_schedule", "plane-spatial"),
        ("margin", float("nan")),
    ],
)
def test_rejects_inappropriate_reference_case(reference, field, value):
    case, directory, _ = reference
    case[field] = value
    with pytest.raises(ValueError):
        ReferencePolicy(case, directory)
