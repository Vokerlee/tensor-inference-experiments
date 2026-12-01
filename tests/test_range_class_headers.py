"""Range classes preserve scale decisions, including boundaries and subnormals."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from range_class_headers import encode, unpack12, gather12
from winograd_input_encoding import scale_exponents


def test_all_finite_bf16_patterns_and_complete_cell_regroupings():
    raw = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    maxima = raw[torch.isfinite(raw)].abs()
    headers = encode(maxima)
    assert headers.payload_bytes == maxima.numel() * 3 // 2
    assert torch.equal(headers.active, maxima > 0)
    for bits in range(2, 9):
        torch.testing.assert_close(headers.exponents(bits), scale_exponents(maxima, bits), rtol=0, atol=0)
        expected = scale_exponents(maxima.reshape(-1, 32).amax(-1), bits)
        torch.testing.assert_close(headers.exponents(bits, grouping=32), expected, rtol=0, atol=0)


def test_odd_header_count_and_corrupt_packing_are_not_silently_accepted():
    maxima = torch.tensor([[0, 1, 127]], dtype=torch.bfloat16)
    headers = encode(maxima)
    assert headers.payload_bytes == 6
    assert unpack12(headers.packed, 3).shape == maxima.shape
    corrupt = headers.packed.clone()
    corrupt[..., -1] = 1
    with pytest.raises(ValueError, match="padding"):
        unpack12(corrupt, 3)
    with pytest.raises(ValueError, match="width"):
        headers.exponents(9)
    with pytest.raises(ValueError, match="complete source"):
        headers.exponents(8, grouping=2)


def test_indexed_header_reads_cross_pairs_and_preserve_explicit_zero_padding():
    maxima = torch.tensor([1, 0, 7, 127, 1e-5], dtype=torch.bfloat16)
    headers = encode(maxima)
    indices = torch.tensor([[4, 3, 0], [1, -1, 2]], dtype=torch.int64)
    selected = gather12(headers.packed, indices, 5)
    expected = unpack12(headers.packed, 5)[indices.clamp_min(0)]
    expected[indices < 0] = 0
    torch.testing.assert_close(selected, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="cell indices"):
        gather12(headers.packed, torch.tensor([5]), 5)
