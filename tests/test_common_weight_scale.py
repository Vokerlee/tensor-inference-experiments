"""Post-block scaling preserves exact path substitutions with general scales."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from common_weight_scale import encode, evaluate, single
from exact_temporal_winograd import prepare as prepare_full
from factored_temporal import evaluate as factored, plan, prepare as prepare_factored
from two_tap_temporal import evaluate as five, prepare as prepare_five, source_plan as five_plan


@pytest.mark.parametrize('limit', [42, 63])
@pytest.mark.parametrize('algorithm', ['five', 'factored'])
def test_general_scales_preserve_direct_bytes_with_multi_k_and_independent_tail(limit, algorithm):
    generator = torch.Generator().manual_seed(49871)
    kernel = torch.randn(3, 300, 11, generator=generator)
    codes, exponent, scale = encode(kernel, limit=limit)
    prepared = prepare_five(codes, exponent)
    evaluator = five
    if algorithm == 'factored':
        prepared = prepare_factored(prepare_full(codes, exponent), prepared)
        evaluator = factored
    source = torch.randint(-63, 64, (4, 17, 512), generator=generator, dtype=torch.int8)
    source[2] = source[1]
    source_exponent = torch.full((4, 17, 2), -3, dtype=torch.int32)
    source_plan = plan(source, source_exponent) if algorithm == 'factored' else five_plan(source, source_exponent)
    actual, stats = evaluate(source, source_exponent, prepared, scale, evaluator, prepared_source=source_plan)
    direct, control = evaluate(source, source_exponent, prepared, scale, evaluator, force_direct=True,
                                prepared_source=source_plan)
    assert actual.numpy().tobytes() == direct.numpy().tobytes()
    assert stats['issued_partial_vectors'] <= control['issued_partial_vectors']
    assert stats['post_scale_scalar_multiplications'] == 17 * 2 * 11 * 2
    tail, issued, multiplications = single(source[:3], source_exponent[:3], prepared, scale)
    # K partials accumulate in the same declared order; scale is after the tap sum.
    expected = None
    for group in range(2):
        start, end = group * 256, (group + 1) * 256
        partial = sum(source[tap, :, start:end].long() @ codes[tap, start:end].long() for tap in range(3))
        partial = partial.float() / 8 * scale[group]
        expected = partial if expected is None else expected + partial
    assert tail.numpy().tobytes() == expected.numpy().tobytes()
    assert issued > 0 and multiplications == 17 * 11 * 2


def test_factored_full_weight_rejection_uses_sliced_five_plan_not_a_wrong_k_axis():
    codes, exponent, scale = encode(torch.ones(3, 512, 3), limit=63)
    prepared = prepare_factored(prepare_full(codes, exponent), prepare_five(codes, exponent))
    assert not prepared.full.eligible.any()
    source = torch.tensor([20, 40, 40, 30], dtype=torch.int8)[:, None, None].expand(4, 5, 512).clone()
    source_exponent = torch.zeros(4, 5, 2, dtype=torch.int32)
    actual, stats = evaluate(source, source_exponent, prepared, scale, factored,
                             prepared_source=plan(source, source_exponent))
    direct, _ = evaluate(source, source_exponent, prepared, scale, factored, force_direct=True)
    assert actual.numpy().tobytes() == direct.numpy().tobytes()
    assert stats['algorithm_row_k_groups']['five'] == 10
    assert stats['algorithm_row_k_groups']['four'] == 0
