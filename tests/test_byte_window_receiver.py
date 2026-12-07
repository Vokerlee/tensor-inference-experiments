"""Exercise exact byte-window execution independently of its source selector."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from byte_window_histogram import histogram, choose
from byte_window_receiver import Receiver, anchors, FAMILIES, LIMITS
from cuda_affine_group import prepare, product as dense_product
from floating_mean_bypass import FloatingSource, product as mean_product
from post_affine_control import AffineEncoding
from ragged_affine_projection import prepare_weights, project


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("valid_k", [1, 64, 128, 256])
def test_window_receivers_preserve_words_and_match_independent_counts(device, valid_k):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(411 + valid_k)
    rows = 17
    codes = rng.integers(0, 512, (1, 32, 256), dtype=np.int32)
    # Dense, middle, near-upper and mixed-sign sparse witnesses. Invalid K/M
    # lanes remain arbitrary so a padded-lane observer cannot silently pass.
    codes[0, :4, :valid_k] = rng.integers(128, 384, (4, valid_k), dtype=np.int32)
    codes[0, 4:8, :valid_k] = rng.integers(256, 512, (4, valid_k), dtype=np.int32)
    codes[0, 0, 0] = 0
    codes[0, 1, 0] = 511
    z = rng.integers(0, 512, (1, 32), dtype=np.int16)
    z[0, :5] = [256, 0, 511, 128, 384]
    steps = rng.uniform(0.001, 0.1, (1, 32)).astype(np.float32)
    source = prepare(
        AffineEncoding(codes, steps, None, -z, "zero-point9-unsigned"), device=device
    )
    w = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
    w[valid_k:] = 0
    scales = rng.uniform(0.001, 0.1, 128).astype(np.float32)
    prefix, _, _ = histogram(codes[0, :rows, :valid_k])
    for floating in (False, True):
        offset = rng.uniform(-0.02, 0.02, (1, 32)).astype(np.float32)
        original = FloatingSource(source, offset) if floating else source
        expected = (mean_product if floating else dense_product)(original, w, scales)
        for family in FAMILIES:
            for limit in LIMITS:
                receiver = Receiver(limit=limit, family=family)
                for _ in range(2):  # Same source, two N panels: no reclassification.
                    result = receiver(
                        original, w, scales, valid_k=valid_k, valid_rows=rows
                    )
                    for actual, baseline in zip(result, expected, strict=True):
                        np.testing.assert_array_equal(
                            actual.cpu().numpy().view(np.uint32),
                            baseline[:rows].cpu().numpy().view(np.uint32),
                        )
                reference = choose(
                    prefix, z[0, :rows], limit=limit, family=family, floating=floating
                )
                work = receiver.report()
                product = work["products"]
                for actual, key in (
                    ("logical_low_array_vectors", "low_vectors"),
                    ("logical_high_array_vectors", "high_vectors"),
                    ("sparse_weight_row_reads", "sparse_weight_rows"),
                    ("integer_center_vector_uses", "nonzero_integer_center_vectors"),
                    ("floating_offset_vector_uses", "floating_offset_vectors"),
                    ("signed_sparse_weight_rows", "negative_sparse_weight_rows"),
                ):
                    assert product[actual] == 2 * reference[key]
                source_work = work["sources"]
                assert source_work["contexts"] == 1 and source_work["rows"] == rows
                for actual, key in (
                    ("source_center_updates", "source_center_updates"),
                    ("sparse_index_bits", "signed_index_bits"),
                    (
                        "additional_source_counter_bits",
                        "additional_source_counter_bits",
                    ),
                    (
                        "additional_source_selector_bits",
                        "additional_source_selector_bits",
                    ),
                ):
                    assert source_work[actual] == reference[key]
                assert product["additional_policy_matrix_products"] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ragged_multigroup_projection_matches_fp32_and_bf16_words(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(18)
    inputs = torch.from_numpy(rng.standard_normal((19, 320), dtype=np.float32)).to(
        device, torch.bfloat16
    )
    weights = prepare_weights(
        rng.standard_normal((137, 320), dtype=np.float32),
        rng.standard_normal(137, dtype=np.float32),
    )
    for arithmetic, mean in (("reference", "none"), ("fp32", "valid")):
        baseline, old = project(
            inputs, weights, bits=9, arithmetic=arithmetic, mean=mean
        )
        for family in ("binary", "header"):
            for limit in (4, 8, 16, 32):
                value, record = project(
                    inputs,
                    weights,
                    bits=9,
                    arithmetic=arithmetic,
                    mean=mean,
                    receiver=Receiver(limit=limit, family=family),
                )
                for dtype in (torch.float32, torch.bfloat16):
                    np.testing.assert_array_equal(
                        value.to(dtype).float().cpu().numpy().view(np.uint32),
                        baseline.to(dtype).float().cpu().numpy().view(np.uint32),
                    )
                for key in (
                    "source_grid_sha256",
                    "weight_grid_sha256",
                    "offset_metadata_sha256",
                ):
                    assert record[key] == old[key]
                assert record["receiver_work"]["sources"]["contexts"] == 2


def test_selector_rejects_non_integer_zero_points_and_unknown_limits():
    with pytest.raises(ValueError, match="zero points"):
        anchors(np.zeros((1, 256), np.int32), np.array([0.5]), limit=4, family="header")
    with pytest.raises(ValueError, match="family/limit"):
        Receiver(limit=True)
