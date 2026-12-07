"""Integer identities and rounded epilogues for signed sparse HIGH service."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cuda_affine_group import DeviceSource
from sparse_high_receiver import HighPlan, product


def witness(device):
    rng = np.random.default_rng(349)
    high = np.zeros((32, 256), np.int8)
    high[0, :3] = [-1, 1, -1]
    high[1, :2] = [1, -1]
    high[2, :64] = rng.integers(-1, 2, 64, dtype=np.int8)
    low = rng.integers(-128, 128, high.shape, dtype=np.int16).astype(np.int8)
    centers = np.linspace(-127, 128, 32, dtype=np.float32)
    centers = centers.round()
    source = DeviceSource(
        torch.from_numpy(low).to(device),
        torch.from_numpy(high).to(device),
        torch.from_numpy(centers).to(device),
        torch.full((32,), 0.015625, device=device),
        (1, 32),
    )
    routing = HighPlan(
        source,
        256,
        4,
        (2,),
        ((0, (0, 1, 2)), (1, (0, 1))),
        (),
        29,
        tuple(np.count_nonzero(high, axis=1)),
        tuple(np.count_nonzero(high, axis=1)),
        sparse_coefficients=((-1, 1, -1), (1, -1)),
        gate_integer_centers=True,
    )
    weights = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
    return source, routing, weights


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_signed_gather_matches_int64_and_pre_scale_restoration(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    source, routing, weights = witness(device)
    scales = np.linspace(0.01, 0.2, 128, dtype=np.float32)
    low = source.low.cpu().numpy().astype(np.int64)
    high = source.high.cpu().numpy().astype(np.int64)
    centers = source.centers.cpu().numpy()
    calls = []
    primitive = torch._int_mm

    def recorded(a, b):
        calls.append(tuple(a.shape))
        return primitive(a, b)

    for floating in (False, True):
        restore = torch.arange(32, device=device, dtype=torch.float32)
        current = (
            replace(routing, integer_restore_centers=restore) if floating else routing
        )
        offset = np.linspace(-0.02, 0.03, 32, dtype=np.float32) if floating else None
        calls.clear()
        with monkeypatch.context() as patch:
            patch.setattr(torch, "_int_mm", recorded)
            raw, actual, work = product(source, weights, scales, current, offset=offset)
        center = restore.cpu().numpy() if floating else centers
        exact = (
            (low + 256 * high) + center[:, None].astype(np.int64)
        ) @ weights.astype(np.int64)
        np.testing.assert_array_equal(raw.cpu().numpy(), exact)
        expected = (
            torch.from_numpy(exact.astype(np.float32)).to(device)
            * source.steps[:, None]
        )
        expected.mul_(torch.from_numpy(scales).to(device)[None])
        if floating:
            sums = weights.sum(0, dtype=np.int32).astype(np.float32) * scales
            expected = (
                expected
                + torch.from_numpy(offset[:, None]).to(device)
                * torch.from_numpy(sums).to(device)[None]
            )
        np.testing.assert_array_equal(
            actual.cpu().numpy().view(np.uint32), expected.cpu().numpy().view(np.uint32)
        )
        assert (
            len(calls) == 2
        )  # Required LOW plus one dense fallback; no selector GEMM.
        assert work["sparse_weight_row_reads"] == 5
        assert work["signed_sparse_weight_rows"] == 3
        assert work["integer_center_vector_uses"] == np.count_nonzero(center)
        assert work["floating_offset_vector_uses"] == (32 if floating else 0)
        assert work["additional_policy_matrix_products"] == 0


def test_signed_metadata_and_restoration_reject_ambiguous_contracts():
    source, routing, weights = witness("cpu")
    scales = np.ones(128, np.float32)
    for coefficients in (((1,), (1, -1)), ((0, 1, 1), (1, -1)), ((1, 1, 1),)):
        with pytest.raises(ValueError, match="signed coefficient"):
            product(
                source,
                weights,
                scales,
                replace(routing, sparse_coefficients=coefficients),
            )
    with pytest.raises(ValueError, match="restoration"):
        product(
            source,
            weights,
            scales,
            replace(routing, integer_restore_centers=torch.zeros(32)),
        )
