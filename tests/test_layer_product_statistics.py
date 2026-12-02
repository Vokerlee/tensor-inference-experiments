"""Per-layer counters must sum to the context and restore patched forwards."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from layer_product_statistics import record_layer_products
from zero_product_rows import elide_zero_rows, product


def operator(name, calls, zero=False):
    def forward():
        calls.append({"layer": name})
        lhs = torch.zeros(1, 3, 4) if zero else torch.ones(1, 3, 4)
        return product(lhs, torch.ones(1, 4, 129), torch.bmm)

    return SimpleNamespace(forward=forward)


def test_two_layer_counts_sum_to_shared_execution_context():
    calls = []
    layers = {
        "active": operator("active", calls),
        "zero": operator("zero", calls, True),
    }
    originals = {name: layer.forward for name, layer in layers.items()}
    with elide_zero_rows() as aggregate, record_layer_products(layers, calls):
        layers["active"].forward()
        layers["zero"].forward()
    assert calls[0]["product_execution"]["selected_row_n128_windows"] == 6
    assert calls[1]["product_execution"]["selected_row_n128_windows"] == 0
    for key in calls[0]["product_execution"]:
        assert sum(row["product_execution"][key] for row in calls) == aggregate[key]
    assert all(layer.forward is originals[name] for name, layer in layers.items())


def test_exception_restores_forward_without_inventing_completed_statistics():
    def fail():
        raise RuntimeError("test stop")

    layer = SimpleNamespace(forward=fail)
    calls = []
    with pytest.raises(RuntimeError, match="test stop"):
        with elide_zero_rows(), record_layer_products({"layer": layer}, calls):
            layer.forward()
    assert layer.forward is fail
    assert calls == []


def test_inactive_counter_context_does_not_add_execution_claims():
    calls = []
    layer = operator("layer", calls)
    with record_layer_products({"layer": layer}, calls):
        layer.forward()
    assert calls == [{"layer": "layer"}]
