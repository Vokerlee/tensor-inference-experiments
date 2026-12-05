from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from exact_dyadic_packing import encode_float_groups, normalize_integer
from probe_spatial_digit_quality import error_record
from producer_exact_audit import check_operator, float_lattice, normalize, prepare
from producer_exact_controls import same_code_controls
from producer_exact_winograd import evaluate, prepare_source


@pytest.mark.parametrize("zeros", [False, True])
def test_independent_replay_all_controls_and_corruption(zeros):
    rng = np.random.default_rng(42)
    patches = rng.normal(size=(2, 257, 6, 6)).astype(np.float32)
    if zeros:
        patches[:] = 0
    else:
        patches[:, :128, :2] *= np.float32(0.125)
        patches[:, 256] = np.float32(1.25)
    weights = rng.normal(size=(5, 257, 3, 3)).astype(np.float32)
    bias = rng.normal(size=5).astype(np.float32)
    source = prepare_source(patches)
    controls, right = same_code_controls(source, weights, bias)
    output, groups = evaluate(source, right, bias)
    results = {"exact-producer-digits": dict(output=output, groups=groups), **controls}
    saved = {
        "producer-exponents": source.grid.exponents.numpy(),
        "common-exponents": source.exponents,
    }
    cases = []
    reference = output.astype(np.float64)
    for key, result in results.items():
        metrics, per_region = error_record(result["output"], reference)
        saved[key + "-region-error-squared"] = per_region
        if "source_exponent_values" in result:
            saved[key + "-exponents"] = result["source_exponent_values"]
        case = dict(
            key=key,
            metrics=metrics,
            groups=result["groups"],
            output_identity=array_identity(result["output"]),
        )
        if "statistics" in result:
            case["statistics"] = result["statistics"]
        cases.append(case)
    op = dict(
        producer=source.statistics,
        cases=cases,
        candidate_same_code_float_identical=bool(
            np.array_equal(output, controls["producer-float"]["output"])
        ),
    )
    integers, outputs = check_operator(patches, weights, bias, reference, op, saved)
    assert integers > 0 and outputs == output.size * 7
    bad = deepcopy(op)
    bad["cases"][0]["groups"][0]["issued_vectors"] += 1
    with pytest.raises(AssertionError):
        check_operator(patches, weights, bias, reference, bad, saved)


def test_independent_lattice_subnormals_negative_zero_and_integer_common_factor():
    values = np.array([[[0.0, -0.0, 2**-149, -(2**-147)]]], np.float32)
    actual, exponent = float_lattice(values)
    expected, ref = encode_float_groups(values)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(exponent, ref)
    codes = np.zeros((2, 3, 512), np.int32)
    codes[:, :, :3] = [-128, 256, 384]
    exps = np.full((2, 3, 2), -8, np.int32)
    independent = normalize(codes, exps)
    production = normalize_integer(codes, exps)
    for a, b in zip(independent[:2], production[:2]):
        np.testing.assert_array_equal(a, b)
    assert independent[2] == production[2]


def test_independent_common_scale_alignment_with_real_rounding():
    rng = np.random.default_rng(16)
    patches = rng.normal(size=(1, 257, 6, 6)).astype(np.float32)
    patches[:, :128, :2] *= np.float32(0.001)
    native = prepare_source(patches)
    _, _, _, _, planes, reference, _, statistics = prepare(patches)
    assert statistics["source_values_changed_by_alignment"] > 0
    np.testing.assert_array_equal(planes, native.codes)
    np.testing.assert_array_equal(reference, native.exponents)
    assert all(native.statistics[k] == v for k, v in statistics.items())
