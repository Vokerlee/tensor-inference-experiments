"""Affine F2 preserves already encoded products without another decision GEMM."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from affine_temporal import integer_oracle, plan


@pytest.mark.parametrize('block', [128, 256])
@pytest.mark.parametrize('mode', ['sum-only', 'all-planes'])
@pytest.mark.parametrize('kind', ['positive', 'constant', 'zero', 'difference-offset'])
def test_exact_products_and_fp32_vector_correction(block, mode, kind):
    generator = torch.Generator().manual_seed(17067)
    source = torch.randint(0, 128, (4, 17, block), generator=generator, dtype=torch.int8)
    if kind == 'constant':
        source.fill_(127)
    elif kind == 'zero':
        source.zero_()
    elif kind == 'difference-offset':
        source = torch.tensor([100, 60, -100, -50], dtype=torch.int8)[:, None, None].expand_as(source)
    exponents = torch.zeros(4, 17, 1, dtype=torch.int32)
    current = plan(source, exponents, block, mode=mode)
    if kind == 'difference-offset' and mode == 'sum-only':
        assert not current.eligible.any()
        return
    assert current.eligible.all()
    if kind != 'zero':
        assert not current.ordinary_eligible.any()
        assert current.correction_vectors.min() >= 1
    weight = torch.randint(-42, 43, (3, block, 13), generator=generator, dtype=torch.int8)
    actual, core, _ = integer_oracle(source, weight, current)
    expected = torch.stack([sum(source[index + tap].long() @ weight[tap].long()
                                for tap in range(3)) for index in range(2)], dim=1)
    assert torch.equal(actual, expected)
    a, b, c = weight.int().unbind(0)
    transformed_weights = torch.stack((a, a+b+c, a-b+c, c))
    # Exercise FP32 scalar-times-prepared-vector, not a precomputed INT64 product.
    corrections = current.offsets[:, :, 0, None].float() * transformed_weights.sum(1)[:, None].float()
    products = core.float() + corrections
    p0, p1, p2, p3 = products.unbind(0)
    floating = torch.stack((2*p0+p1+p2, p1-p2-2*p3), dim=1)*.5
    assert torch.equal(floating, expected.float())


def test_scale_alignment_and_invalid_input():
    source = torch.full((4, 2, 256), 63, dtype=torch.int8)
    exponents = torch.tensor([0, 1, 0, 1], dtype=torch.int32)[:, None, None].expand(4, 2, 1)
    current = plan(source, exponents, mode='all-planes')
    assert current.eligible.all()
    exponents = exponents.clone()
    exponents[1] = 50
    assert not plan(source, exponents, mode='all-planes').eligible.any()
    source[0, 0, 0] = -128
    with pytest.raises(ValueError):
        plan(source, exponents)


def test_wide_symmetric_range_cannot_be_repaired_by_a_scalar_shift():
    source = torch.zeros(4, 1, 256, dtype=torch.int8)
    source[0, 0, :128] = 127
    source[2, 0, :128] = -127
    source[0, 0, 128:] = -127
    source[2, 0, 128:] = 127
    assert not plan(source, torch.zeros(4, 1, 1, dtype=torch.int32), mode='all-planes').eligible.any()
