"""Projected residual moments have a static range and reduce source L2 error."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cache_residual_moment import encode, principal_basis
from continuation_codec import encode as source_encode, quantize


@pytest.mark.parametrize('rank', [1, 4])
@pytest.mark.parametrize('moment_bits', [4, 8])
def test_orthogonal_moment_quantization_never_increases_input_error(rank, moment_bits):
    torch.manual_seed(44172)
    values = torch.randn(24, 2, 128).bfloat16()
    cells = source_encode(values.reshape(-1, 128), group=128)
    codes, exponent = quantize(cells, 4, block=128)
    exponent = exponent.reshape(24, 2)
    base = torch.ldexp(codes.double().reshape_as(values), exponent[..., None])
    basis, _ = torch.linalg.qr(torch.randn(2, 128, rank, dtype=torch.float64), mode='reduced')
    result = encode(values, base, exponent, basis, bits=moment_bits)
    original_error = (base - values.double()).square().sum(-1)
    new_error = (result.reconstructed - values.double()).square().sum(-1)
    assert torch.all(new_error <= original_error + 1e-12)
    assert result.codes.dtype == torch.int8
    assert result.exponents.shape == (2, rank)
    assert int(result.codes.abs().max()) <= (1 << (moment_bits - 1)) - 1


def test_weight_only_basis_prefix_and_invalid_unrounded_base():
    torch.manual_seed(44173)
    basis, eigenvalues = principal_basis(torch.randn(32, 13), group=16, rank=4)
    torch.testing.assert_close(basis.transpose(1, 2) @ basis, torch.eye(4).double().expand(2, 4, 4))
    assert eigenvalues.shape == (2, 16)
    values = torch.ones(3, 2, 16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match='half-step'):
        encode(values, values.double() + 1, torch.zeros(3, 2, dtype=torch.int32), basis)
