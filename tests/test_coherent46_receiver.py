"""Full-word native Karatsuba products versus independent wide complex dots."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent46_receiver import _encode, prepare, replay
from complex_winograd import ORBITS, scheme


@pytest.mark.parametrize(
    "source_guard,weight_guard",
    [
        ("fixed-half", "fixed-half"),
        ("sum-aware", "fixed-half"),
        ("fixed-half", "sum-aware"),
        ("sum-aware", "sum-aware"),
    ],
)
@pytest.mark.parametrize("channels,outputs", [(32, 7), (257, 129)])
def test_wide_complex_dot_reference_has_identical_complete_words(
    source_guard, weight_guard, channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    x = (
        torch.from_numpy(rng.standard_normal((2, channels, 6, 6), dtype=np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    w = (
        torch.from_numpy(
            rng.standard_normal((outputs, channels, 3, 3), dtype=np.float32)
        )
        .bfloat16()
        .float()
        .numpy()
    )
    p = prepare(w, weight_guard=weight_guard)
    result = replay(x, p, source_guard=source_guard)
    maps = scheme()
    source = (
        (maps.input @ torch.from_numpy(x).to(torch.complex64) @ maps.input.t())
        .permute(2, 3, 0, 1)
        .contiguous()
        .numpy()
    )
    acc = np.zeros((6, 6, 2, outputs), np.complex64)
    for first in range(0, channels, 256):
        for i, j, pair in ORBITS:
            lhs, alpha, _ = _encode(
                source[i, j, :, first : first + 256], source_guard, pair == (i, j)
            )
            for panel in range(0, outputs, 128):
                rhs, beta = p.banks[first, panel, i, j]
                ar, br = lhs[0].astype(np.int64), rhs[0].astype(np.int64).T
                if len(lhs) == 1:
                    pr = ar @ br
                    pi = np.zeros_like(pr)
                else:
                    ai, bi = lhs[1].astype(np.int64), rhs[1].astype(np.int64).T
                    pr = ar @ br - ai @ bi
                    pi = (
                        ar @ bi + ai @ br
                    )  # Independent four-dot identity, no sum-product.
                real = pr.astype(np.float32) * alpha[:, None]
                real *= beta[None, :]
                imag = pi.astype(np.float32) * alpha[:, None]
                imag *= beta[None, :]
                value = real + np.complex64(1j) * imag
                acc[i, j, :, panel : panel + 128] += value
                if pair != (i, j):
                    acc[pair[0], pair[1], :, panel : panel + 128] += value.conj()
    expected = (
        (maps.output @ torch.from_numpy(acc.transpose(2, 3, 0, 1)) @ maps.output.t())
        .numpy()
        .real
    )
    np.testing.assert_array_equal(
        result.output.view(np.uint32), expected.copy().view(np.uint32)
    )
    work = result.work
    assert work["fixed_return_vectors"] == work["issued_vectors"]
    assert work["fixed_fp32_return_bytes"] == 512 * work["issued_vectors"]
    assert work["retained_plane_bytes"] == (36 + 16) * 2 * min(outputs, 128) * 8
    assert work["integer_recombine_scalar_additions"] == 3 * 10 * 2 * outputs * (
        (channels + 255) // 256
    )
    assert work["policy_matrix_products"] == 0
    assert work["observer_scalar_additions"] == (
        10 * 2 * channels if source_guard == "sum-aware" else 0
    )


def test_zero_support_and_invalid_contracts_are_explicit():
    x = np.zeros((1, 32, 6, 6), np.float32)
    p = prepare(np.zeros((7, 32, 3, 3), np.float32))
    r = replay(x, p)
    assert r.work["issued_vectors"] == 0 and r.work["scalar_scale_multiplies"] > 0
    np.testing.assert_array_equal(r.output.view(np.uint32), 0)
    with pytest.raises(ValueError):
        replay(x, p, source_guard="unknown")
    with pytest.raises(ValueError):
        replay(x, p, mode="f4-int8")
