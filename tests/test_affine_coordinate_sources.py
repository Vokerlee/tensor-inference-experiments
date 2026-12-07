import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_coordinate_sources import encode
from post_affine_control import encode as encode8
from unsigned_affine9 import encode as encode9


@pytest.mark.parametrize("bits", ((8, 8), (9, 9), (8, 9), (9, 8)))
@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_typed_coordinate_products_match_separate_integer_oracles(bits, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(576)
    values = rng.standard_normal((2, 128, 256)).astype(np.float32)
    values[:, 0] = 0
    weights = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
    scales = np.linspace(0.01, 0.1, 128, dtype=np.float32)
    coordinates = encode(values, bits, device=device)
    actual = coordinates.contribution(weights, scales).cpu().numpy()
    expected = []
    for first, width in enumerate(bits):
        source = (
            encode9(values[first : first + 1])
            if width == 9
            else encode8(values[first : first + 1], mode="zero-point8")
        )
        assert coordinates.encodings[first].codes.dtype == (
            np.int32 if width == 9 else np.int8
        )
        exact = (
            source.codes[0].astype(np.int64) + source.centers[0, :, None]
        ) @ weights.astype(np.int64)
        result = np.multiply(
            exact.astype(np.float32), source.steps[0, :, None], dtype=np.float32
        )
        expected.append(np.multiply(result, scales[None], dtype=np.float32))
    np.testing.assert_array_equal(
        actual.view(np.uint32), np.concatenate(expected).view(np.uint32)
    )
    assert coordinates.low_row_vectors == 256
    assert coordinates.high_row_vectors == 128 * sum(width == 9 for width in bits)


@pytest.mark.parametrize("bits", (8, 9))
def test_uniform_hash_layout_stays_identical_to_original_batched_encoder(bits):
    values = np.arange(2 * 8 * 256, dtype=np.float32).reshape(2, 8, 256)
    source = encode9(values) if bits == 9 else encode8(values, mode="zero-point8")
    old = hashlib.sha256()
    for value in (source.codes, source.steps, source.centers):
        old.update(np.ascontiguousarray(value).tobytes())
    new = hashlib.sha256()
    encode(values, (bits, bits), device="cpu").update_hash(new)
    assert old.hexdigest() == new.hexdigest()
