from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_producer_clip_scores import run_case
from probe_spatial_digit_quality import error_record
from producer_clip_audit import check_operator
from producer_clip_scores import POLICIES, prepare_diagonal, table
from winograd_precision_control import coefficients


def tiny_case(zeros):
    rng = np.random.default_rng(16)
    patches = rng.normal(size=(1, 257, 6, 6)).astype(np.float32)
    if zeros:
        patches[:] = 0
    weight = rng.normal(size=(3, 257, 3, 3)).astype(np.float32)
    bias = rng.normal(size=3).astype(np.float32)
    scores = table(patches, prepare_diagonal(weight))
    _, right = coefficients(patches, weight)
    reference = np.zeros((1, 3, 4, 4), np.float64)
    saved = dict(
        base_exponents=scores.base_exponents,
        source_scores=scores.scores,
        diagonal_scores=scores.weighted_scores,
        candidate_valid=scores.valid,
        weight_diagonal=prepare_diagonal(weight),
    )
    cases = []
    for policy in POLICIES:
        values, choice, case = run_case(scores, policy, right, bias)
        metrics, errors = error_record(values, reference)
        case.update(key=policy, metrics=metrics)
        saved[policy + "-choices"] = choice
        saved[policy + "-region-error-squared"] = errors
        cases.append(case)
    return patches, weight, bias, reference, dict(cases=cases), saved


@pytest.mark.parametrize("zeros", [False, True])
def test_independent_scores_decisions_and_complete_outputs(zeros):
    args = tiny_case(zeros)
    integers, outputs, score_count = check_operator(*args)
    assert integers == 16 * 4 * 3 * 2 * 5
    assert outputs == 1 * 3 * 4 * 4 * 5
    assert score_count == 4 * 1 * 3 * 6 * 6


@pytest.mark.parametrize("field", ["choices", "logical_tree_adds", "issued_vectors"])
def test_reject_changed_choice_or_deployed_work(field):
    args = list(tiny_case(False))
    if field == "choices":
        args[-1]["source-sse-choices"][0, 0, 0, 0] = 9
    elif field == "logical_tree_adds":
        args[-2]["cases"][3]["selection"][field] += 1
    else:
        args[-2]["cases"][3]["groups"][0][field] += 1
    with pytest.raises(AssertionError):
        check_operator(*args)
