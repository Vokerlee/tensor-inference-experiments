"""Explicit own-engine products preserve bounded integer dot results."""

import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from winograd_streaming import product, use_product_backend


LIBRARY = os.environ.get('TIE_PRODUCT_LIBRARY')


def test_invalid_backend_is_rejected_and_default_cpu_path_is_unchanged():
    with pytest.raises(ValueError, match='backend'):
        with use_product_backend('unknown'):
            pass
    a, b = torch.ones(2, 3, 5), torch.ones(2, 5, 7)
    with use_product_backend('torch'):
        assert torch.equal(product(a, b), torch.bmm(a, b))
    assert torch.equal(product(a, b), torch.bmm(a, b))


@pytest.mark.skipif(not torch.cuda.is_available() or not LIBRARY,
                    reason='CUDA and explicit TIE_PRODUCT_LIBRARY required')
@pytest.mark.parametrize('shape', [(3, 0, 256, 3), (3, 1, 128, 13), (4, 17, 256, 128), (2, 129, 256, 3)])
@torch.inference_mode()
def test_engine_integer_products_are_byte_identical_to_torch_and_context_resets(shape):
    planes, rows, reduction, columns = shape
    generator = torch.Generator(device='cuda').manual_seed(49761)
    a = torch.randint(-127, 128, (planes, rows, reduction), generator=generator, device='cuda').bfloat16()
    b = torch.randint(-127, 128, (planes, reduction, columns), generator=generator, device='cuda').bfloat16()
    reference = product(a, b)
    with use_product_backend('engine', LIBRARY):
        actual = product(a, b)
        assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
        with pytest.raises(ValueError, match='CUDA BF16'):
            product(a.float(), b.float())
    assert torch.equal(product(a, b).view(torch.int32), reference.view(torch.int32))
