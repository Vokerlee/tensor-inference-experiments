"""Independent exact-integer and direct-reuse comparisons for factor extraction."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_temporal_winograd import prepare as prepare_full
from factored_temporal import evaluate, plan, prepare
from two_tap_temporal import prepare as prepare_five


def weights(codes, exponents, block):
    return prepare(prepare_full(codes, exponents, block), prepare_five(codes, exponents, block))


@pytest.mark.parametrize("block", [128, 256])
def test_wide_even_planes_recover_exact_products_and_reduce_strong_fallback(block):
    # b=c gives a wide but exactly divisible source sum; the difference is zero.
    source = torch.full((4, 3, block), 100, dtype=torch.int8)
    source[0] = 60
    source[3] = 40
    exponent = torch.full((4, 3, 1), -3, dtype=torch.int32)
    kernel = torch.ones(3, block, 7, dtype=torch.int8)
    kernel_exponent = torch.full((1, 7), -4, dtype=torch.int32)
    prepared = weights(kernel, kernel_exponent, block)
    actual, stats = evaluate(source, exponent, prepared)
    direct, control = evaluate(source, exponent, prepared, force_direct=True)
    expected = torch.tensor([260, 240], dtype=torch.float32)[None, :, None] * block / 128
    assert torch.equal(actual, expected.expand_as(actual))
    assert actual.numpy().tobytes() == direct.numpy().tobytes()
    assert stats["factored_four_rows"] == 3
    assert stats["issued_partial_vectors"] == 9 < control["issued_partial_vectors"] == 15


@pytest.mark.parametrize("seed", [49801, 49803, 49809])
def test_mixed_exponents_and_multiple_k_groups_preserve_direct_bytes(seed):
    generator = torch.Generator().manual_seed(seed)
    source = torch.randint(-127, 128, (4, 27, 512), generator=generator, dtype=torch.int8)
    # Guarantee some exact factors and some rejected odd wide transforms.
    source[:, :9] = (torch.div(source[:, :9].int(), 2, rounding_mode="trunc") * 2).to(torch.int8)
    source[2, :6] = source[1, :6]
    exponent = torch.randint(-4, 2, (4, 27, 2), generator=generator, dtype=torch.int32)
    exponent[:, :9] = -2
    kernel = torch.randint(-40, 41, (3, 512, 13), generator=generator, dtype=torch.int8)
    kernel_exponent = torch.randint(-5, 1, (2, 13), generator=generator, dtype=torch.int32)
    prepared = weights(kernel, kernel_exponent, 256)
    actual, stats = evaluate(source, exponent, prepared)
    direct, control = evaluate(source, exponent, prepared, force_direct=True)
    assert actual.numpy().tobytes() == direct.numpy().tobytes()
    assert stats["issued_partial_vectors"] <= control["issued_partial_vectors"]
    assert sum(stats["algorithm_row_k_groups"].values()) == 54
    assert stats["factored_four_rows"] > 0


def test_odd_wide_plane_and_out_of_contract_weights_are_rejected():
    source = torch.full((4, 1, 256), 100, dtype=torch.int8)
    source[2, 0, 0] = 101
    _, _, _, allowed, _, _ = plan(source, torch.zeros(4, 1, 1, dtype=torch.int32))
    assert not allowed.item()
    kernel = torch.full((3, 256, 1), 64, dtype=torch.int8)
    with pytest.raises(ValueError, match="W7"):
        weights(kernel, torch.zeros(1, 1, dtype=torch.int32), 256)


def test_inverse_near_integer_bound_matches_independent_int64_convolution():
    source = torch.tensor([126, 126, 126, -126], dtype=torch.int8)[:, None, None].expand(4, 2, 256).clone()
    exponent = torch.zeros(4, 2, 1, dtype=torch.int32)
    kernel = torch.tensor([63, 1, 63], dtype=torch.int8)[:, None, None].expand(3, 256, 3).clone()
    prepared = weights(kernel, torch.zeros(1, 3, dtype=torch.int32), 256)
    actual, stats = evaluate(source, exponent, prepared)
    expected = torch.stack([sum(source[o + tap].long() @ kernel[tap].long() for tap in range(3))
                            for o in range(2)], dim=1).float()
    assert actual.numpy().tobytes() == expected.numpy().tobytes()
    assert stats["factored_four_rows"] == 2
