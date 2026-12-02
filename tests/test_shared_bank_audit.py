"""Independent request/storage checks reject altered shared-bank evidence."""

import copy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_filter_context import routed
from shared_bank_audit import audit_bank, audit_shared_call


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    directory = tmp_path_factory.mktemp("shared-bank")
    torch.manual_seed(7411)
    layer = torch.nn.Conv2d(256, 129, 3, padding=1).eval()
    record = {"case": "shared", "calls": []}
    with torch.no_grad(), routed(
        {"conv": layer},
        record,
        mode="auto",
        format="ipot8-r12",
        margin=1,
        tile_batch=2,
        output=directory,
        shared_weights=True,
    ):
        layer(torch.randn(1, 256, 5, 7))
    row = record["calls"][0]
    with np.load(directory / row["decisions"], allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    return (
        record["shared_weight_banks"][0],
        record["routed_weight_preparation"],
        row,
        arrays,
    )


def check(evidence):
    bank, preparation, row, arrays = evidence
    audit_bank(bank, preparation)
    return audit_shared_call(
        row, arrays, bank, format="ipot8-r12", margin=1, tile_batch=2
    )


def test_real_receiver_evidence_has_independently_consistent_geometry(evidence):
    assert check(evidence) == evidence[2]["integer_partial_vectors"]


@pytest.mark.parametrize(
    "mutation",
    [
        "map",
        "hash",
        "capacity",
        "rhs_shape",
        "request_count",
        "request_trace",
        "source_scan",
        "extra_epoch",
    ],
)
def test_mutated_maps_flags_counts_or_epoch_fields_are_rejected(evidence, mutation):
    modified = copy.deepcopy(evidence)
    bank, preparation, row, arrays = modified
    if mutation == "map":
        bank["first_physical_planes"][0] += 1
    elif mutation == "hash":
        preparation[0]["logical_weight_plane_sha256"][0] = "0" * 64
    elif mutation == "capacity":
        bank["bank_code_bytes"] += 1
    elif mutation == "rhs_shape":
        bank["rhs_panel_nonzero"] = bank["rhs_panel_nonzero"][:-1]
    elif mutation == "request_count":
        row["shared_receiver"]["conditional_fused_panel_requests"] += 1
    elif mutation == "source_scan":
        row["shared_receiver"]["source_code_values_scanned_for_program_flags"] -= 256
    elif mutation == "request_trace":
        arrays["shared_epoch_000000_fused_panel_requests"][0, 0, 0] ^= True
    else:
        arrays["shared_epoch_999999_fused_panel_requests"] = np.zeros(1, np.bool_)
    with pytest.raises(ValueError):
        check(modified)
