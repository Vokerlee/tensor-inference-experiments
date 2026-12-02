"""Affine F2 preserves already encoded products without another decision GEMM."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_temporal import integer_oracle, plan


@pytest.mark.parametrize("block", [128, 256])
@pytest.mark.parametrize("mode", ["sum-only", "all-planes"])
@pytest.mark.parametrize("kind", ["positive", "constant", "zero", "difference-offset"])
def test_exact_products_and_fp32_vector_correction(block, mode, kind):
    generator = torch.Generator().manual_seed(17067)
    source = torch.randint(
        0, 128, (4, 17, block), generator=generator, dtype=torch.int8
    )
    if kind == "constant":
        source.fill_(127)
    elif kind == "zero":
        source.zero_()
    elif kind == "difference-offset":
        source = torch.tensor([100, 60, -100, -50], dtype=torch.int8)[
            :, None, None
        ].expand_as(source)
    exponents = torch.zeros(4, 17, 1, dtype=torch.int32)
    current = plan(source, exponents, block, mode=mode)
    if kind == "difference-offset" and mode == "sum-only":
        assert not current.eligible.any()
        return
    assert current.eligible.all()
    if kind != "zero":
        assert not current.ordinary_eligible.any()
        assert current.correction_vectors.min() >= 1
    weight = torch.randint(
        -42, 43, (3, block, 13), generator=generator, dtype=torch.int8
    )
    actual, core, _ = integer_oracle(source, weight, current)
    expected = torch.stack(
        [
            sum(source[index + tap].long() @ weight[tap].long() for tap in range(3))
            for index in range(2)
        ],
        dim=1,
    )
    assert torch.equal(actual, expected)
    a, b, c = weight.int().unbind(0)
    transformed_weights = torch.stack((a, a + b + c, a - b + c, c))
    # Exercise FP32 scalar-times-prepared-vector, not a precomputed INT64 product.
    corrections = (
        current.offsets[:, :, 0, None].float()
        * transformed_weights.sum(1)[:, None].float()
    )
    products = core.float() + corrections
    p0, p1, p2, p3 = products.unbind(0)
    floating = torch.stack((2 * p0 + p1 + p2, p1 - p2 - 2 * p3), dim=1) * 0.5
    assert torch.equal(floating, expected.float())


def test_scale_alignment_and_invalid_input():
    source = torch.full((4, 2, 256), 63, dtype=torch.int8)
    exponents = torch.tensor([0, 1, 0, 1], dtype=torch.int32)[:, None, None].expand(
        4, 2, 1
    )
    current = plan(source, exponents, mode="all-planes")
    assert current.eligible.all()
    exponents = exponents.clone()
    exponents[1] = 50
    assert not plan(source, exponents, mode="all-planes").eligible.any()
    source[0, 0, 0] = -128
    with pytest.raises(ValueError):
        plan(source, exponents)


def test_wide_symmetric_range_cannot_be_repaired_by_a_scalar_shift():
    source = torch.zeros(4, 1, 256, dtype=torch.int8)
    source[0, 0, :128] = 127
    source[2, 0, :128] = -127
    source[0, 0, 128:] = -127
    source[2, 0, 128:] = 127
    assert not plan(
        source, torch.zeros(4, 1, 1, dtype=torch.int32), mode="all-planes"
    ).eligible.any()


@pytest.mark.parametrize("block", [128, 256])
def test_static_weight_offsets_preserve_products_and_fp32_arithmetic(block):
    from affine_temporal import affine_weight_oracle, prepare_weights

    generator = torch.Generator().manual_seed(17068)
    source = torch.randint(
        0, 128, (4, 17, block), generator=generator, dtype=torch.int8
    )
    weight = torch.randint(
        35, 64, (3, block, 13), generator=generator, dtype=torch.int8
    )
    current = plan(
        source, torch.zeros(4, 17, 1, dtype=torch.int32), block, mode="all-planes"
    )
    prepared = prepare_weights(weight, torch.zeros(1, 13, dtype=torch.int32), block)
    assert current.eligible.all() and prepared.eligible.all()
    assert not prepared.ordinary_eligible.any()
    actual, core, source_correction, weight_correction = affine_weight_oracle(
        current, prepared
    )
    expected = torch.stack(
        [
            sum(source[index + tap].long() @ weight[tap].long() for tap in range(3))
            for index in range(2)
        ],
        dim=1,
    )
    assert torch.equal(actual, expected)
    left = current.transformed[:, :, 0].float()
    offsets = current.offsets[:, :, 0].float()
    source_float = offsets[..., None] * prepared.sums[:, 0, None].float()
    weight_float = (left.sum(-1) + block * offsets)[..., None] * prepared.offsets[
        :, 0, None
    ].float()
    assert torch.equal(source_float, source_correction.float())
    assert torch.equal(weight_float, weight_correction.float())
    p0, p1, p2, p3 = ((core.float() + source_float) + weight_float).unbind(0)
    floating = torch.stack((2 * p0 + p1 + p2, p1 - p2 - 2 * p3), dim=1) * 0.5
    assert torch.equal(floating, expected.float())


def test_wide_weight_columns_need_fallback_and_w8_requires_explicit_bounds():
    from affine_temporal import prepare_weights

    weight = torch.full((3, 256, 1), 63, dtype=torch.int8)
    weight[:, 128:] = -63
    assert not prepare_weights(
        weight, torch.zeros(1, 1, dtype=torch.int32)
    ).eligible.any()
    weight.fill_(64)
    prepared = prepare_weights(weight, torch.zeros(1, 1, dtype=torch.int32))
    assert prepared.eligible.all()
    assert not prepared.original_int7_groups.any()


def test_fp32_bounds_admit_wider_aligned_originals_without_rounding_changes():
    from affine_temporal import affine_weight_oracle, exact_fp32_mask, prepare_weights

    source = torch.full((4, 7, 256), 120, dtype=torch.int8)
    exponents = torch.tensor([0, 1, 0, 1], dtype=torch.int32)[:, None, None].expand(
        4, 7, 1
    )
    assert not plan(source, exponents, mode="all-planes").eligible.any()
    current = plan(source, exponents, mode="all-planes", require_original_int8=False)
    generator = torch.Generator().manual_seed(17069)
    weight = torch.randint(-7, 8, (3, 256, 13), generator=generator, dtype=torch.int8)
    prepared = prepare_weights(weight, torch.zeros(1, 13, dtype=torch.int32))
    assert exact_fp32_mask(current, prepared).all()
    actual, core, _, _ = affine_weight_oracle(current, prepared)
    aligned = source.long() << exponents
    expected = torch.stack(
        [
            sum(aligned[index + tap] @ weight[tap].long() for tap in range(3))
            for index in range(2)
        ],
        dim=1,
    )
    assert torch.equal(actual, expected)
    left = current.transformed[:, :, 0].float()
    offsets = current.offsets[:, :, 0].float()
    first = offsets[..., None] * prepared.sums[:, 0, None].float()
    second = (left.sum(-1) + 256 * offsets)[..., None] * prepared.offsets[
        :, 0, None
    ].float()
    p0, p1, p2, p3 = ((core.float() + first) + second).unbind(0)
    floating = torch.stack((2 * p0 + p1 + p2, p1 - p2 - 2 * p3), dim=1) * 0.5
    assert torch.equal(floating, expected.float())
    huge_exponents = torch.full((4, 7, 1), 20, dtype=torch.int32)
    huge_exponents[0] = 0
    huge = plan(
        torch.zeros_like(source),
        huge_exponents,
        mode="all-planes",
        require_original_int8=False,
    )
    assert exact_fp32_mask(
        huge, prepared
    ).all()  # inactive planes do not enlarge the anchor
    source = source.clone()
    source[0] = 0
    source[0, :, 0] = 1
    huge = plan(source, huge_exponents, mode="all-planes", require_original_int8=False)
    assert huge.eligible.all()  # each transform plane is constant or has range1
    assert not exact_fp32_mask(huge, prepared).any()
