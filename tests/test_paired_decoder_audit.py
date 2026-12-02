"""Independent routing ledgers must reject changed masks and hidden work."""

import copy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_bilinear_runtime import prepare
from paired_bilinear_convolution import convolution
from paired_decoder_audit import audit_call


@pytest.fixture(scope="module")
def controls():
    torch.manual_seed(62725)
    x = torch.randn(1, 256, 5, 7)
    w = torch.randn(129, 256, 3, 3)
    records = {}
    for mode, format in [
        ("f2", None),
        ("sfc46", None),
        ("auto", "dyadic3"),
        ("auto", "pot"),
        ("auto", "int8-r12"),
        ("auto", "int8-r16"),
        ("auto", "int12-r12"),
        ("auto", "ipot8-r12"),
        ("auto", "ipot12-r12"),
    ]:
        names = ("f2", "sfc46") if mode == "auto" else (mode,)
        families = {
            name: prepare(w, family=name, observer_format=format) for name in names
        }
        y, stats, decisions = convolution(x, families, mode=mode, tile_batch=3)
        records[(mode, format)] = (
            {"input_shape": list(x.shape), "output_shape": list(y.shape), **stats},
            {key: value.numpy() for key, value in decisions.items()},
        )
    return records


@pytest.mark.parametrize(
    "mode,format",
    [
        ("f2", None),
        ("sfc46", None),
        ("auto", "dyadic3"),
        ("auto", "pot"),
        ("auto", "int8-r12"),
        ("auto", "int8-r16"),
        ("auto", "int12-r12"),
        ("auto", "ipot8-r12"),
        ("auto", "ipot12-r12"),
    ],
)
def test_independent_geometry_observer_and_peak_ledger_matches_executor(
    controls, mode, format
):
    row, decisions = controls[(mode, format)]
    assert (
        audit_call(row, decisions, mode=mode, format=format, margin=1, tile_batch=3)
        == row["integer_partial_vectors"]
    )


@pytest.mark.parametrize(
    "field",
    [
        "integer_partial_vectors",
        "observed_source_groups",
        "prepared_weight_code_bytes",
        "stored_factor_bytes",
        "decoded_factor_bytes",
        "maximum_fp32_source_bytes",
        "maximum_encoded_source_bytes",
        "maximum_selected_product_bytes",
        "source_residual_formation_scalars",
    ],
)
def test_understated_work_or_memory_is_rejected(controls, field):
    row, decisions = copy.deepcopy(controls[("auto", "dyadic3")])
    row[field] -= 1
    with pytest.raises(ValueError, match="storage or materialization"):
        audit_call(
            row, decisions, mode="auto", format="dyadic3", margin=1, tile_batch=3
        )


def test_changed_mask_or_observer_work_is_rejected(controls):
    row, decisions = copy.deepcopy(controls[("auto", "pot")])
    decisions["selected_sfc46"][0] = ~decisions["selected_sfc46"][0]
    with pytest.raises(ValueError, match="saved decisions"):
        audit_call(row, decisions, mode="auto", format="pot", margin=1, tile_batch=3)
    row, decisions = copy.deepcopy(controls[("auto", "pot")])
    row["observer"]["scalar_multiplications"] = 0
    with pytest.raises(ValueError, match="observer work"):
        audit_call(row, decisions, mode="auto", format="pot", margin=1, tile_batch=3)


@pytest.mark.parametrize(
    "field",
    [
        "integer_component_squares",
        "integer_additions_before_reductions",
        "integer_reduction_additions",
        "source_fractional_residual_roundings",
    ],
)
def test_integer_work_cannot_be_omitted_from_ledger(controls, field):
    row, decisions = copy.deepcopy(controls[("auto", "int8-r12")])
    row["observer"][field] = 0
    with pytest.raises(ValueError, match="observer work"):
        audit_call(
            row, decisions, mode="auto", format="int8-r12", margin=1, tile_batch=3
        )
