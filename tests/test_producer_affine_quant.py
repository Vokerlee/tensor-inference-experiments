"""Packed signed codes, real offsets, logical tails and constant-cell accuracy."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_affine_quant import encode


@pytest.mark.parametrize("bits", range(2, 9))
@pytest.mark.parametrize("binary", (True, False))
def test_packed_codes_reconstruct_the_declared_affine_source(bits, binary):
    x = np.random.default_rng(42).normal(size=(3, 384)).astype(np.float32)
    packed = encode(x, bits=bits, binary=binary)
    q = packed.codes()
    assert q.dtype == np.int8 and q.shape == x.shape
    assert q.min() >= -(1 << (bits - 1)) and q.max() < (1 << (bits - 1))
    scale = np.repeat(packed.steps(), 256, axis=-1)[:, :384]
    offset = np.repeat(packed.offsets, 128, axis=-1)[:, :384]
    np.testing.assert_array_equal(
        packed.values(), q.astype(np.float32) * scale + offset
    )
    assert np.max(np.abs(packed.values().astype(np.float64) - x) / scale) <= 0.50001
    assert packed.payload_bytes == 3 * (
        384 * bits // 8 + 3 * 4 + 2 * (2 if binary else 4)
    )


def test_tiny_and_large_constant_cells_remain_exact_including_short_receiver_tail():
    x = np.repeat(np.array([[1e-20, -1e20, 0]], np.float32), 128, axis=-1)
    p = encode(x)
    assert not p.codes().any()
    assert p.values().tobytes() == x.tobytes()
    assert p.offsets.tobytes() == np.array([[1e-20, -1e20, 0]], np.float32).tobytes()


def test_masked_tail_does_not_invent_zero_in_positive_group_range():
    x = np.tile(np.linspace(100, 101, 384, dtype=np.float32), (2, 1))
    p = encode(x, cell=256)
    assert (p.offsets > 99).all()
    assert np.max(np.abs(p.values() - x)) < 0.05


def test_nonfinite_or_non_byte_aligned_inputs_are_rejected():
    with pytest.raises(ValueError):
        encode(np.full((1, 128), np.inf, np.float32))
    with pytest.raises(ValueError):
        encode(np.zeros((1, 3), np.float32))
