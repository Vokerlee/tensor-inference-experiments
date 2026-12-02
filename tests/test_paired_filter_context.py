"""Layer integration must preserve decisions and restore replaced forwards."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_filter_context import routed


@pytest.mark.parametrize(
    "mode,format",
    [
        ("f2", None),
        ("sfc46", None),
        ("auto", "dyadic3"),
        ("auto", "int8-r12"),
        ("auto", "ipot12-r12"),
    ],
)
def test_context_retains_actual_decisions_counters_and_restores_layers(
    tmp_path, mode, format
):
    torch.manual_seed(62724)
    layer = torch.nn.Conv2d(256, 129, 3, padding=1).eval()
    forward = layer.forward
    record = {"case": "test", "calls": []}
    with torch.no_grad(), routed(
        {"conv": layer},
        record,
        mode=mode,
        format=format,
        margin=1,
        tile_batch=3,
        output=tmp_path,
    ):
        output = layer(torch.randn(1, 256, 5, 7))
    assert layer.forward == forward and output.shape == (1, 129, 5, 7)
    call = record["calls"][0]
    assert call["regions"] == 4
    assert (
        call["integer_partial_vectors"]
        == call["product_execution"]["dense_row_n128_windows"]
    )
    with np.load(tmp_path / call["decisions"], allow_pickle=False) as arrays:
        assert arrays["selected_sfc46"].shape == (4,)
        assert int(arrays["selected_sfc46"].sum()) == call["selected_sfc46_regions"]
        assert ("estimated_f2" in arrays) == (mode == "auto")
    assert len(record["routed_weight_preparation"]) == (2 if mode == "auto" else 1)
    if format == "int8-r12":
        prepared = record["routed_weight_preparation"][0]
        assert prepared["observer_arithmetic"]["postscale_dtype"] == "torch.float32"
        assert len(prepared["decoded_factor_sha256"]) == 5
        assert call["maximum_fractional_residual_bytes"] > 0
        assert call["observer"]["integer_coefficient_multiplications"] > 0
        assert "scalar_multiplications" not in call["observer"]
    if format is not None and format.startswith("ipot"):
        prepared = record["routed_weight_preparation"][0]
        assert (
            prepared["observer_arithmetic"]["coefficient_encoding"] == "signed_pot_tags"
        )
        assert prepared["observer_arithmetic"]["coefficient_bits"] == 12
        assert call["observer"]["integer_coefficient_multiplications"] == 0
        assert call["observer"]["integer_coefficient_shift_selections"] > 0


def test_exception_restores_replaced_forward(tmp_path):
    layer = torch.nn.Conv2d(256, 129, 3, padding=1)
    narrow = torch.nn.Conv2d(32, 128, 3, padding=1)
    forward = layer.forward
    narrow_forward = narrow.forward
    with pytest.raises(RuntimeError, match="test interruption"):
        with torch.no_grad(), routed(
            {"conv": layer, "narrow": narrow},
            {"case": "x", "calls": []},
            mode="f2",
            format=None,
            margin=1,
            tile_batch=3,
            output=tmp_path,
        ):
            raise RuntimeError("test interruption")
    assert layer.forward == forward
    assert narrow.forward == narrow_forward
