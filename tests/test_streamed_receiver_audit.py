"""Streamed work validation rejects changed inverse/copy/buffer ledgers."""

import copy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_filter_context import routed
from shared_bank_audit import audit_bank
from streamed_receiver_audit import audit_streamed_call


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    directory = tmp_path_factory.mktemp("streamed-work")
    torch.manual_seed(7430)
    layer = torch.nn.Conv2d(511, 129, 3, padding=1).eval()
    record = {"case": "stream", "calls": []}
    with torch.no_grad(), routed(
        {"conv": layer},
        record,
        mode="auto",
        format="ipot8-r12",
        margin=1,
        tile_batch=2,
        output=directory,
        shared_weights=True,
        stream_inverse=True,
    ):
        layer(torch.randn(1, 511, 5, 7))
    row = record["calls"][0]
    with np.load(directory / row["decisions"], allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    bank = record["shared_weight_banks"][0]
    audit_bank(bank, record["routed_weight_preparation"])
    return row, arrays, bank


def check(evidence):
    row, arrays, bank = evidence
    return audit_streamed_call(
        row, arrays, bank, format="ipot8-r12", margin=1, tile_batch=2
    )


def test_executed_streamed_layer_has_independent_work_and_buffer_checks(evidence):
    assert check(evidence) == evidence[0]["integer_partial_vectors"]


@pytest.mark.parametrize(
    "field",
    [
        "streamed_inverse_scalar_additions",
        "streamed_inverse_scalar_multiplications",
        "streamed_inverse_coefficient_uses",
        "lhs_bf16_conversion_values",
        "rhs_code_plane_gather_values",
        "source_code_concatenation_values",
        "maximum_raw_product_bytes",
        "explicit_result_buffer_upper_bound_bytes",
        "proposed_int8_argument_panel_bytes",
        "proposed_int8_result_panel_bound_bytes",
        "materialized_return_output_bytes",
        "maximum_reference_argument_temporaries_bytes",
        "conditional_fused_panel_requests",
    ],
)
def test_mutated_stream_inverse_counts_and_storage_are_rejected(evidence, field):
    changed = copy.deepcopy(evidence)
    changed[0]["shared_receiver"][field] += 1
    with pytest.raises(ValueError):
        check(changed)
