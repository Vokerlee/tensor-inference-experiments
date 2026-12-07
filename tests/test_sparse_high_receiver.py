from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cuda_affine_group import prepare, product as dense_product
from floating_mean_bypass import FloatingSource, product as folded_product
from post_affine_control import AffineEncoding
from sparse_high_receiver import plan, product


@pytest.mark.parametrize("valid_k", [1, 64, 128, 256])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_routes_match_dense_int64_and_both_epilogues(valid_k, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(9073)
    rows = 128
    high = np.zeros((rows, 256), np.int32)
    # Route witnesses include zero/all-one/near-one/sparse and dense, while
    # padding deliberately carries arbitrary HIGH bits with zero weights.
    for row in range(rows):
        degree = min(
            [0, 1, 2, 4, 5, valid_k // 2, max(0, valid_k - 1), valid_k][row % 8],
            valid_k,
        )
        high[row, :degree] = 1
    high[:, valid_k:] = rng.integers(0, 2, (rows, 256 - valid_k))
    low = rng.integers(0, 256, (rows, 256), dtype=np.int32)
    codes = (low + 256 * high)[None]
    centers = rng.integers(-511, 1, (1, rows), dtype=np.int16)
    steps = np.full((1, rows), 0.015625, np.float32)
    s = prepare(
        AffineEncoding(codes, steps, None, centers, "zero-point9-unsigned"),
        device=device,
    )
    w = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
    w[valid_k:] = 0
    scales = np.full(128, 0.03125, np.float32)
    offset = (rng.standard_normal((1, rows)) / 16).astype(np.float32)
    plain = dense_product(s, w, scales)
    folded = folded_product(FloatingSource(s, offset), w, scales)
    for complement in (False, True):
        for limit in (0, 1, 2, 4):
            routing = plan(s, valid_k=valid_k, limit=limit, complement=complement)
            calls = []
            primitive = torch._int_mm

            def recorded(a, b):
                calls.append((len(a), tuple(b.shape)))
                return primitive(a, b)

            for floating, expected in ((None, plain), (offset, folded)):
                calls.clear()
                with monkeypatch.context() as patch:
                    patch.setattr(torch, "_int_mm", recorded)
                    raw, actual, work = product(s, w, scales, routing, offset=floating)
                q = codes[0].astype(np.int64) - 128
                if floating is None:
                    q += centers[0, :, None] + 128
                exact = q @ w.astype(np.int64)
                np.testing.assert_array_equal(raw.cpu().numpy(), exact)
                for x, y in zip((raw, actual), expected, strict=True):
                    np.testing.assert_array_equal(
                        x.cpu().numpy().view(np.uint32), y.cpu().numpy().view(np.uint32)
                    )
                assert (
                    len(calls)
                    == work["host_low_dot_calls"] + work["host_high_dot_calls"]
                )
                assert [n for n, _ in calls] == [work["host_low_dot_rows"]] + (
                    [work["host_high_dot_rows"]] if routing.dense else []
                )
                assert work["logical_high_array_vectors"] == len(routing.dense)
                assert work["additional_policy_matrix_products"] == 0


@pytest.mark.parametrize("planes,m", [(1, 1), (1, 16), (1, 17), (2, 128)])
def test_cuda_internal_padding_and_allone_skip(planes, m):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.cuda.set_per_process_memory_fraction(0.5)
    codes = np.full((planes, m, 256), 511, np.int32)
    source = prepare(
        AffineEncoding(
            codes,
            np.ones((planes, m), np.float32),
            None,
            np.zeros((planes, m), np.int16),
            "zero-point9-unsigned",
        ),
        device="cuda",
    )
    w = np.full((256, 128), 127, np.int8)
    raw, scaled, work = product(
        source, w, np.ones(128, np.float32), plan(source, limit=0)
    )
    np.testing.assert_array_equal(raw.cpu().numpy(), 511 * 127 * 256)
    np.testing.assert_array_equal(scaled.cpu().numpy(), raw.cpu().numpy())
    assert work["host_high_dot_calls"] == 0 and work["logical_high_array_vectors"] == 0
    assert work["complement_high_rows"] == planes * m
    assert work["host_low_dot_rows"] == (256 if planes == 2 else 32)


def test_nonzero_weight_tail_is_rejected():
    codes = np.zeros((1, 1, 256), np.int32)
    source = prepare(
        AffineEncoding(
            codes,
            np.ones((1, 1), np.float32),
            None,
            np.zeros((1, 1), np.int16),
            "zero-point9-unsigned",
        ),
        device="cpu",
    )
    with pytest.raises(ValueError, match="zero-padded"):
        product(
            source,
            np.ones((256, 128), np.int8),
            np.ones(128, np.float32),
            plan(source, valid_k=64),
        )
