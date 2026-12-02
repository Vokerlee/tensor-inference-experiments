"""Independent checks distinguish bound choices from live observer decisions."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_filter_context import routed
from reference_policy import ReferencePolicy
from reference_policy_audit import audit_reference_call, audit_reference_case
from streamed_receiver_audit import audit_streamed_call


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    root = tmp_path_factory.mktemp("reference-policy-audit")
    torch.manual_seed(7455)
    layer = torch.nn.Conv2d(511, 129, 3, padding=1).eval()
    values = torch.randn(1, 511, 5, 7)
    settings = dict(
        mode="auto",
        format="ipot8-r12",
        margin=1,
        tile_batch=3,
        output=root,
        shared_weights=True,
    )
    reference = {"case": "auto-r1-ipot8-r12-shared-bank", "calls": []}
    with torch.no_grad(), routed({"conv": layer}, reference, **settings):
        layer(values)
        reference["calls"][0]["input_index"] = 0
    reference["status"] = "complete"
    current = {"case": "control", "calls": []}
    with torch.no_grad(), routed(
        {"conv": layer},
        current,
        **settings,
        stream_inverse=True,
        reference_policy=ReferencePolicy(reference, root)
    ):
        layer(values + 0.125)
        current["calls"][0]["input_index"] = 0

    def load(case):
        with np.load(
            root / case["calls"][0]["decisions"], allow_pickle=False
        ) as archive:
            return {key: archive[key].copy() for key in archive.files}

    return current, load(current), reference, load(reference)


def check(evidence):
    case, arrays, reference, golden = evidence
    audit_reference_case(case, reference)
    mask = audit_reference_call(
        case["calls"][0], arrays, reference["calls"][0], golden, 0
    )
    return audit_streamed_call(
        case["calls"][0],
        arrays,
        case["shared_weight_banks"][0],
        format="ipot8-r12",
        margin=1,
        tile_batch=3,
        reference_mask=mask,
    )


def test_bound_reference_still_audits_current_observer_work_and_streamed_geometry(
    evidence,
):
    assert check(evidence) == evidence[0]["calls"][0]["integer_partial_vectors"]


@pytest.mark.parametrize(
    "mutation", ["live", "chosen", "reference_hash", "call", "coverage", "input"]
)
def test_rejects_unbound_choices_or_false_current_decisions(evidence, mutation):
    changed = deepcopy(evidence)
    case, arrays, _, _ = changed
    if mutation in ("live", "chosen"):
        key = "live_selected_sfc46" if mutation == "live" else "selected_sfc46"
        arrays[key][0] = ~arrays[key][0]
    elif mutation == "coverage":
        case["reference_policy"]["replayed_calls"] += 1
    elif mutation == "input":
        case["calls"][0]["input_index"] += 1
    else:
        key = (
            "reference_decisions_sha256"
            if mutation == "reference_hash"
            else "reference_call"
        )
        case["calls"][0]["reference_policy"][key] = "different"
    with pytest.raises(ValueError):
        check(changed)


def test_offline_metadata_without_explicit_reference_binding_is_rejected(evidence):
    case, arrays, _, _ = evidence
    with pytest.raises(ValueError):
        audit_streamed_call(
            case["calls"][0],
            arrays,
            case["shared_weight_banks"][0],
            format="ipot8-r12",
            margin=1,
            tile_batch=3,
        )
