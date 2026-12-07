from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cuda_affine_group import DeviceSource, prepare
from floating_mean_bypass import FloatingSource
from post_affine_control import AffineEncoding
from sparse_high_receiver import Receiver, plan, product


@pytest.mark.parametrize("valid_k", [1, 64, 256])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fused_integer_centers_preserve_extreme_raw_and_scaled_words(valid_k, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(433 + valid_k)
    codes = rng.integers(0, 256, (1, 128, 256), dtype=np.int32)
    degrees = [0, 1, min(4, valid_k), max(0, valid_k - 1), valid_k]
    for row in range(128):
        codes[0, row, : degrees[row % len(degrees)]] += 256
    centers = np.resize(np.array([-511, -256, -128, 0], np.int16), 128)[None]
    source = prepare(
        AffineEncoding(
            codes,
            np.full((1, 128), 0.015625, np.float32),
            None,
            centers,
            "zero-point9-unsigned",
        ),
        device=device,
    )
    weights = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
    weights[:, 0] = -128
    weights[:, 1] = 127
    weights[valid_k:] = 0
    scales = np.linspace(0.001, 0.1, 128, dtype=np.float32)
    for limit in (0, 1, 2, 4):
        old = plan(source, valid_k=valid_k, limit=limit)
        new = plan(source, valid_k=valid_k, limit=limit, fuse_integer_center=True)
        previous = product(source, weights, scales, old)
        actual = product(source, weights, scales, new)
        oracle = (codes[0].astype(np.int64) + centers[0, :, None]) @ weights.astype(
            np.int64
        )
        np.testing.assert_array_equal(actual[0].cpu().numpy(), oracle)
        for a, b in zip(actual[:2], previous[:2], strict=True):
            np.testing.assert_array_equal(
                a.cpu().numpy().view(np.uint32), b.cpu().numpy().view(np.uint32)
            )
        assert actual[2]["complement_restore_vector_adds"] == 0
        assert actual[2]["complement_sumw_vector_uses"] == 0
        assert (
            actual[2]["logical_high_array_vectors"]
            == previous[2]["logical_high_array_vectors"]
        )
        assert (
            actual[2]["sparse_weight_row_reads"]
            == previous[2]["sparse_weight_row_reads"]
        )
        if new.fused_centers is not None:
            assert actual[2]["fused_complement_rows"] == len(new.complement)
            with pytest.raises(ValueError, match="floating-offset"):
                product(
                    source, weights, scales, new, offset=np.zeros((1, 128), np.float32)
                )


def test_center_adjustment_is_shared_over_panels_and_float_offset_stays_unfused():
    source = prepare(
        AffineEncoding(
            np.full((1, 32, 256), 511, np.int32),
            np.ones((1, 32), np.float32),
            None,
            np.zeros((1, 32), np.int16),
            "zero-point9-unsigned",
        ),
        device="cpu",
    )
    receiver = Receiver(limit=4, fuse_integer_center=True)
    weights = np.full((256, 128), 127, np.int8)
    scales = np.ones(128, np.float32)
    for _ in range(3):
        receiver(source, weights, scales, valid_k=256, valid_rows=32)
    r = receiver.report()
    assert r["sources"]["integer_center_scalar_updates"] == 32
    assert r["sources"]["fused_center_reference_payload_bytes"] == 128
    assert r["products"]["fused_complement_rows"] == 96
    assert r["products"]["complement_restore_vector_adds"] == 0
    assert r["products"]["existing_affine_center_vector_uses"] == 96
    folded = FloatingSource(source, np.full((1, 32), 0.125, np.float32))
    ordinary = Receiver(limit=4)
    for current in (receiver, ordinary):
        current(folded, weights, scales, valid_k=256, valid_rows=32)
    assert receiver.routing.fused_centers is None
    a = receiver(folded, weights, scales, valid_k=256, valid_rows=32)[1]
    b = ordinary(folded, weights, scales, valid_k=256, valid_rows=32)[1]
    np.testing.assert_array_equal(a.numpy().view(np.uint32), b.numpy().view(np.uint32))


def test_fusion_requires_the_prepared_integer_center_domain():
    source = DeviceSource(
        torch.zeros((32, 256), dtype=torch.int8),
        torch.ones((32, 256), dtype=torch.int8),
        torch.full((32,), 129.0),
        torch.ones(32),
        (1, 32),
    )
    with pytest.raises(ValueError, match="integer centers"):
        plan(source, fuse_integer_center=True)
