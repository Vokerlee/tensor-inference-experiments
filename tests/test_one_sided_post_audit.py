import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from one_sided_post_audit import check_case, parts256
from one_sided_post_precision import CASES, evaluate, split256
from probe_spatial_digit_quality import error_record
from winograd_precision_control import coefficients


def fixture(key):
    rng = np.random.default_rng(42)
    patches = rng.normal(size=(2, 257, 6, 6)).astype(np.float32)
    weight = rng.normal(size=(3, 257, 3, 3)).astype(np.float32)
    bias = rng.normal(size=3).astype(np.float32)
    reference = rng.normal(size=(2, 3, 4, 4)).astype(np.float64)
    result, groups = evaluate(*coefficients(patches, weight), bias, key)
    metrics, errors = error_record(result, reference)
    case = dict(
        key=key,
        source_code_limit=CASES[key][0],
        weight_code_limit=CASES[key][1],
        groups=groups,
        metrics=metrics,
        output_identity=array_identity(result),
    )
    return (
        patches,
        weight,
        bias,
        reference,
        case,
        {key + "-region-error-squared": errors},
    )


@pytest.mark.parametrize("key", list(CASES))
def test_independent_complete_one_sided_replay_with_k_tail(key):
    args = fixture(key)
    assert check_case(*args) == (2 * 16 * 8 * 3, args[3].size)


@pytest.mark.parametrize("field", ["integer", "work", "metrics", "scale"])
def test_independent_replay_rejects_modified_evidence(field):
    args = list(fixture("a32639w8"))
    args[4] = copy.deepcopy(args[4])
    case = args[4]
    if field == "integer":
        case["groups"][0]["integer_output_identity"]["sha256"] = "0" * 64
    elif field == "work":
        case["groups"][0]["issued_vectors"] += 1
    elif field == "metrics":
        case["metrics"]["relative_l2"] += 1
    else:
        case["groups"][0]["source_steps"]["sha256"] = "0" * 64
    with pytest.raises(AssertionError):
        check_case(*args)


def test_independent_signed_byte_split_matches_complete_supported_domain():
    values = np.arange(-32639, 32640, dtype=np.int32)
    for actual, expected in zip(parts256(values), split256(values)):
        np.testing.assert_array_equal(actual, expected)
