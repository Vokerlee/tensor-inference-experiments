"""CUDA compaction must preserve integer states and on-device floating energy."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_integer_gating import predict as gated
from paired_integer_observer import FORMATS, prepare, predict
from test_paired_integer_observer import fixture


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("format", FORMATS)
def test_cuda_compaction_and_empty_groups_keep_dense_states(format):
    geometry, q, e, scales = fixture(513)
    flags = torch.ones(q.shape[:-1], dtype=torch.bool)
    flags[0, 0, 0] = False
    flags[1, :, 2] = False
    q[~flags] = 0
    e[~flags] = 0
    cpu_metadata = prepare(geometry, format)
    metadata = cpu_metadata.to(device="cuda")
    cpu = predict(q, scales, e, cpu_metadata)
    dense = predict(q.cuda(), scales.cuda(), e.cuda(), metadata)
    compact = gated(q.cuda(), scales.cuda(), e.cuda(), metadata, flags.cuda())
    for key in (
        "energy",
        "projection_accumulator",
        "residual_accumulator",
        "first_components",
        "second_components",
    ):
        assert torch.equal(getattr(dense, key), getattr(compact, key)), key
        if key != "energy":
            assert torch.equal(getattr(cpu, key), getattr(dense, key).cpu()), key
    zero = torch.zeros_like(q, device="cuda")
    empty = gated(
        zero, scales.cuda(), zero, metadata, torch.zeros_like(flags, device="cuda")
    )
    assert torch.count_nonzero(empty.energy) == 0
    assert empty.work["integer_component_squares"] == 0
    assert empty.work["observer_active_groups"] == 0
