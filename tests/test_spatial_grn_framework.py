"""Pinned-framework imports and actual ordered normalization transport."""

from pathlib import Path
import sys

import numpy as np
import torch
from timm.layers.grn import GlobalResponseNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import capture_vision_grn
from probe_spatial_grn_transport import transport
from spatial_norm_transport import basis


def test_capture_module_uses_the_installed_grn_class():
    assert capture_vision_grn.GlobalResponseNorm is GlobalResponseNorm


@torch.inference_mode()
def test_actual_framework_norm_and_affine_transport_with_real_edges():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1, 7, 9, 7))
    layer = GlobalResponseNorm(7, dtype=torch.float64)
    layer.weight.copy_(torch.from_numpy(rng.normal(size=7)))
    layer.bias.copy_(torch.from_numpy(rng.normal(size=7)))
    source = torch.from_numpy(x)
    g = source.norm(p=2, dim=(1, 2), keepdim=True)
    n = (g / (g.mean(-1, keepdim=True) + layer.eps)).numpy()
    moved = transport(basis(x), layer.weight.numpy(), layer.bias.numpy(), n)
    np.testing.assert_allclose(
        moved, basis(layer(source).numpy()), rtol=2e-14, atol=2e-14
    )


@torch.inference_mode()
def test_zero_detail_rows_remain_zero_with_nonzero_bias_and_dynamic_channel_gains():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1, 4, 4, 7)).astype(np.float32)
    v = basis(x)
    v[:, 0, 1:] = 0
    v[:, 1:] = 0
    gamma = np.linspace(-2, 2, 7, dtype=np.float32)
    beta = np.linspace(1, 2, 7, dtype=np.float32)
    g = torch.from_numpy(x).norm(p=2, dim=(1, 2), keepdim=True)
    n = (g / (g.mean(-1, keepdim=True) + 1e-6)).numpy()
    result = transport(v, gamma, beta, n)
    assert not result[:, 0, 1:].any() and not result[:, 1:].any()
