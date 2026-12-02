"""Receiving arithmetic and row/panel partition invariance checks."""

import os
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from projection_receiving_backend import ReceivingBackend


def test_torch_backend_keeps_native_bias_arithmetic():
    source = torch.arange(24, dtype=torch.float32).reshape(3, 8).bfloat16() / 7
    weight = torch.arange(40, dtype=torch.float32).reshape(5, 8).bfloat16() / 11
    bias = torch.arange(5).bfloat16()
    backend = ReceivingBackend("torch-bf16linear")
    assert torch.equal(
        backend(source, weight, bias), functional.linear(source, weight, bias)
    )
    assert backend.record == {"name": "torch-bf16linear"}


def test_backend_configuration_requires_explicit_library():
    with pytest.raises(ValueError):
        ReceivingBackend("unknown")
    with pytest.raises(ValueError):
        ReceivingBackend("engine-bf16linear")
    with pytest.raises(ValueError):
        ReceivingBackend("torch-bf16linear", Path("unexpected.so"))


@pytest.mark.parametrize("name", ["engine-bf16linear", "ordered-k128linear"])
@pytest.mark.parametrize("shape", [(37, 257, 129), (256, 4096, 384), (384, 16384, 384)])
@torch.inference_mode()
def test_native_projection_is_bitwise_invariant_under_compaction_and_panels(
    name, shape
):
    library = os.environ.get("TENSOR_ENGINE_LIBRARY")
    if not library:
        pytest.skip("set TENSOR_ENGINE_LIBRARY for explicit native integration checks")
    backend = ReceivingBackend(name, Path(library))
    m, k, n = shape
    generator = torch.Generator("cuda").manual_seed(93821)
    source = torch.randn(
        (m, k), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    weight = (
        torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=generator)
        / 17
    )
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16, generator=generator)
    complete = backend(source, weight, bias)
    restored = torch.empty_like(complete)
    order = torch.randperm(m, device="cuda", generator=generator)
    groups = [order[:1], order[1:18], order[18:]]
    for rows in groups:
        if not len(rows):
            continue
        for left in range(0, n, 128):
            destination = restored[:, left : left + 128]
            value = backend(
                source.index_select(0, rows),
                weight[left : left + 128],
                bias[left : left + 128],
            )
            destination.index_copy_(0, rows, value)
    assert (
        complete.float().cpu().numpy().tobytes()
        == restored.float().cpu().numpy().tobytes()
    )
