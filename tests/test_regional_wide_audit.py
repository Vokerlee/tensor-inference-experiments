import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from probe_spatial_digit_quality import error_record
from regional_wide_audit import check_case, encode_rows
from regional_wide_source import encode_source, evaluate


def fixture(bits):
    rng = np.random.default_rng(bits)
    patches = rng.normal(size=(2, 257, 6, 6)).astype(np.float32)
    weights = rng.normal(size=(3, 257, 3, 3)).astype(np.float32)
    bias = rng.normal(size=3).astype(np.float32)
    reference = rng.normal(size=(2, 3, 4, 4)).astype(np.float64)
    output, groups = evaluate(patches, weights, bias, bits)
    metrics, per_region = error_record(output, reference)
    case = dict(
        activation_bits=bits,
        weight_bits=8,
        groups=groups,
        metrics=metrics,
        output_identity=array_identity(output),
        parent_eight_bit_integer_and_retirement_identical=bits == 8,
    )
    return (
        patches,
        weights,
        bias,
        reference,
        case,
        {f"a{bits}-region-error-squared": per_region},
    )


@pytest.mark.parametrize("bits", [8, 9, 10, 11])
def test_independent_complete_wide_replay_including_k_tail(bits):
    args = fixture(bits)
    assert check_case(*args) == (2 * args[3].size, args[3].size)


@pytest.mark.parametrize(
    "field", ["metrics", "integer", "presence", "transform", "scale"]
)
def test_independent_replay_rejects_changed_statistics(field):
    args = list(fixture(11))
    args[4] = copy.deepcopy(args[4])
    c = args[4]
    if field == "metrics":
        c["metrics"]["sum_squared_error"] += 1
    elif field == "integer":
        c["groups"][0]["integer_output_identity"]["sha256"] = "0" * 64
    elif field == "presence":
        c["groups"][0]["forced_f2_presence_digit_pair_vectors"][0][0] += 1
    elif field == "transform":
        c["groups"][0]["source_transform_identity"]["sha256"] = "0" * 64
    else:
        c["groups"][0]["source_step_identity"]["sha256"] = "0" * 64
    with pytest.raises((AssertionError, ValueError)):
        check_case(*args)


@pytest.mark.parametrize("bits", [8, 9, 10, 11])
def test_independent_quantizer_keeps_subnormal_and_zero_rows(bits):
    x = np.zeros((3, 2, 6, 6), np.float32)
    x[1] = np.nextafter(np.float32(0), np.float32(1))
    x[2] = np.linspace(-1, 1, 72, dtype=np.float32).reshape(2, 6, 6)
    expected = encode_source(x, bits)
    codes, steps, clamps = encode_rows(x, bits)
    np.testing.assert_array_equal(codes, expected.codes)
    np.testing.assert_array_equal(steps, expected.steps)
    assert clamps == expected.minimum_step_clamped_groups
