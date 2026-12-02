from pathlib import Path
import sys
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_temporal import exact_fp32_mask, plan, prepare_weights
from affine_temporal_execution import prepare, prepare_source, evaluate
from two_tap_temporal import direct_group


@pytest.mark.parametrize("block", [128, 256])
@pytest.mark.parametrize("groups", [1, 3])
@pytest.mark.parametrize(
    "kind", ["positive", "mixed", "constant", "wider", "weight-offset"]
)
def test_exact_old_direct_and_abstract_cost_gates(block, groups, kind):
    generator = torch.Generator().manual_seed(6071201)
    q = torch.randint(
        -127, 128, (4, 9, block * groups), generator=generator, dtype=torch.int8
    )
    exponents = torch.zeros(4, 9, groups, dtype=torch.int32)
    w = torch.randint(
        -42, 43, (3, block * groups, 17), generator=generator, dtype=torch.int8
    )
    if kind == "positive":
        q = q.abs()
    elif kind == "constant":
        q.fill_(127)
    elif kind == "wider":
        q.fill_(120)
        exponents[1] = 1
        exponents[3] = 1
        w = torch.randint(-7, 8, w.shape, generator=generator, dtype=torch.int8)
    elif kind == "weight-offset":
        q = q.abs()
        w = w.abs() + 20
    scales = torch.randint(-4, 5, (groups, 17), generator=generator, dtype=torch.int32)
    weights = prepare(w, scales, block)
    expected = None
    for group in range(groups):
        first, last = group * block, (group + 1) * block
        partial, _ = direct_group(
            q[:, :, first:last], exponents[:, :, group], w[:, first:last], scales[group]
        )
        expected = partial if expected is None else expected + partial
    shared = prepare_source(q, exponents, block)
    for budget, cost, force in (
        (0, 0.0, False),
        (10**9, 0.0, False),
        (0, 10**9, False),
        (0, 0.0, True),
    ):
        output, stats = evaluate(
            q,
            exponents,
            weights,
            prepared_source=shared,
            setup_budget_vectors=budget,
            vector_update_cost=cost,
            force_direct=force,
        )
        assert torch.equal(output, expected)
        assert stats["issued_partial_vectors"] <= stats["direct_reuse_partial_vectors"]
        if force or budget or cost:
            assert stats["affine_selected_rows"] == 0
    if kind in ("positive", "constant", "weight-offset"):
        _, stats = evaluate(q, exponents, weights, prepared_source=shared)
        assert stats["affine_selected_rows"] > 0


def test_plan_borrow_and_cost_validation():
    q = torch.zeros(4, 2, 256, dtype=torch.int8)
    e = torch.zeros(4, 2, 1, dtype=torch.int32)
    w = prepare(
        torch.zeros(3, 256, 7, dtype=torch.int8), torch.zeros(1, 7, dtype=torch.int32)
    )
    source = prepare_source(q, e)
    with pytest.raises(ValueError):
        evaluate(q.clone(), e, w, prepared_source=source)
    with pytest.raises(ValueError):
        evaluate(q, e, w, vector_update_cost=float("nan"))
    with pytest.raises(ValueError):
        evaluate(q, e, w, setup_budget_vectors=True)


@pytest.mark.parametrize("block", [128, 256])
@pytest.mark.parametrize("groups", [1, 3])
def test_full_int8_weights_use_explicit_bounds_and_match_direct(block, groups):
    generator = torch.Generator().manual_seed(60691)
    source = torch.randint(
        0, 128, (4, 9, block * groups), generator=generator, dtype=torch.int8
    )
    exponents = torch.zeros(4, 9, groups, dtype=torch.int32)
    codes = torch.randint(
        -7, 8, (3, block * groups, 17), generator=generator, dtype=torch.int8
    )
    for group in range(groups):
        codes[0, group * block, 0] = 127
    scales = torch.zeros(groups, 17, dtype=torch.int32)
    weights = prepare(codes, scales, block)
    assert not weights.affine.original_int7_groups.any()
    output, stats = evaluate(source, exponents, weights)
    direct, _ = evaluate(source, exponents, weights, force_direct=True)
    assert torch.equal(output, direct)
    assert stats["affine_selected_rows"] > 0


def test_w8_rejects_representable_operands_with_inexact_fp32_correction():
    source = torch.full((4, 1, 256), 127, dtype=torch.int8)
    source[2, 0, 0] = 126
    exponents = torch.zeros(4, 1, 1, dtype=torch.int32)
    codes = torch.full((3, 256, 1), 127, dtype=torch.int8)
    weights = prepare(codes, torch.zeros(1, 1, dtype=torch.int32))
    current = prepare_source(source, exponents)
    assert current.affine.eligible.all() and weights.affine.eligible.all()
    assert current.affine.aligned_maxima.amax() == 127
    assert not exact_fp32_mask(current.affine, weights.affine).any()
    output, stats = evaluate(source, exponents, weights, prepared_source=current)
    direct, _ = evaluate(source, exponents, weights, force_direct=True)
    assert torch.equal(output, direct)
    assert stats["affine_selected_rows"] == 0
    assert output[0, 0, 0] == 3 * 256 * 127**2 - 127

    exact, integer_stats = evaluate(
        source, exponents, weights, prepared_source=current, epilogue="int32"
    )
    assert torch.equal(exact, direct)
    assert integer_stats["affine_selected_rows"] == 1
    assert integer_stats["integer_core_conversion_values"] == 4
    assert integer_stats["integer_output_conversion_values"] == 2


@pytest.mark.parametrize("block", [128, 256])
@pytest.mark.parametrize("groups", [1, 3])
def test_integer_epilogue_preserves_full_width_weight_results(block, groups):
    generator = torch.Generator().manual_seed(60692)
    source = torch.randint(
        0, 128, (4, 9, block * groups), generator=generator, dtype=torch.int8
    )
    exponents = torch.zeros(4, 9, groups, dtype=torch.int32)
    codes = torch.randint(
        64, 128, (3, block * groups, 17), generator=generator, dtype=torch.int8
    )
    scales = torch.randint(-4, 5, (groups, 17), generator=generator, dtype=torch.int32)
    weights = prepare(codes, scales, block)
    result, stats = evaluate(source, exponents, weights, epilogue="int32")
    direct, _ = evaluate(source, exponents, weights, force_direct=True)
    assert torch.equal(result, direct)
    assert stats["affine_selected_rows"] > 0
    assert stats["integer_epilogue_rows"] > 0
    assert (
        stats["integer_core_conversion_values"]
        == 2 * stats["integer_output_conversion_values"]
    )


def test_integer_epilogue_wider_alignment_and_zero_weight_modular_narrowing():
    generator = torch.Generator().manual_seed(60693)
    source = torch.full((4, 3, 256), 120, dtype=torch.int8)
    exponents = torch.tensor([0, 1, 0, 1], dtype=torch.int32)[:, None, None].expand(
        4, 3, 1
    )
    codes = torch.randint(-7, 8, (3, 256, 17), generator=generator, dtype=torch.int8)
    for spread, weight in (
        (exponents, codes),
        (exponents * 31, torch.zeros_like(codes)),
    ):
        weights = prepare(weight, torch.zeros(1, 17, dtype=torch.int32))
        result, _ = evaluate(source, spread, weights, epilogue="int32")
        direct, _ = evaluate(source, spread, weights, force_direct=True)
        assert torch.equal(result, direct)
    with pytest.raises(ValueError):
        evaluate(source, exponents, weights, epilogue="unknown")
