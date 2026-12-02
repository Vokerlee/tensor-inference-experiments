"""Model wrappers restore original forwards after a failed candidate run."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from symbolic_fourier import sfc4
from winograd_scale_decoder import changed
from flat_bilinear_convolution import (
    prepare as prepare_flat,
    convolution as convolve_flat,
)
from symbolic_fourier_46 import sfc4_46
from sana_bilinear_decoder import mixed


def test_zero_aware_mixed_context_attributes_narrow_layer_product_counts():
    layer = torch.nn.Conv2d(32, 7, 3, padding=1).eval()
    record = {"calls": []}
    with mixed(
        {"layer": layer}, record, method="sfc4-46", tile_batch=3, zero_aware=True
    ):
        layer(torch.ones(1, 32, 5, 7))
    counts = record["calls"][0]["product_execution"]
    assert counts["dense_row_n128_windows"] == 144
    for key in counts:
        assert counts[key] == record["product_execution"][key]


def test_flat_context_injects_46_product_filter_and_restores_forward():
    layer = torch.nn.Conv2d(32, 7, 3, padding=1).eval()
    original = layer.forward
    record = {"calls": []}
    with pytest.raises(RuntimeError, match="test stop"):
        with changed(
            {"layer": layer},
            record,
            activation_format="linear",
            weight_format="linear",
            tile=4,
            tile_batch=3,
            scheme_factory=lambda weight: sfc4_46(),
            prepare_fn=prepare_flat,
            convolution_fn=convolve_flat,
        ):
            output = layer(torch.ones(1, 32, 5, 7))
            assert output.shape == (1, 7, 5, 7)
            assert record["prepared_weight_geometry"][0]["planes"] == 46
            assert record["calls"][0]["integer_partial_vectors"] == 184
            raise RuntimeError("test stop")
    assert layer.forward == original


def test_rectangular_context_records_49_planes_and_restores_after_failure():
    layer = torch.nn.Conv2d(32, 7, 3, padding=1).eval()
    original = layer.forward
    record = {"calls": []}
    with pytest.raises(RuntimeError, match="deliberate interruption"):
        with changed(
            {"layer": layer},
            record,
            activation_format="linear",
            weight_format="linear",
            tile=4,
            tile_batch=3,
            scheme_factory=lambda weight: sfc4().torch(
                dtype=torch.float32, device=weight.device
            ),
        ):
            with torch.inference_mode():
                assert layer(torch.ones(1, 32, 5, 7)).shape == (1, 7, 5, 7)
            assert record["prepared_weight_geometry"][0]["planes"] == 49
            assert record["calls"][0]["integer_partial_vectors"] == 49 * 4
            raise RuntimeError("deliberate interruption")
    assert layer.forward.__func__ is original.__func__
    assert layer.forward.__self__ is original.__self__
