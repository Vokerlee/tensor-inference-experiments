from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from activation_high_correction import multiply
from array_evidence_audit import array_identity
from audit_nested_binary_precision import check_group
from nested_binary_precision import prepare
from opportunistic_precision import select_refinement


@pytest.mark.parametrize("threshold", [0, 4, 8])
def test_direct_audit_matches_actual_sparse_receiver_and_detects_false_work(threshold):
    rng = np.random.default_rng(59)
    source = rng.uniform(-20, 20, (2, 5, 256)).astype(np.float32)
    source[:, :, 0] = 254
    source[:, 1, 1:8] = -180
    shared = prepare(source)
    selected = (
        shared.coarse
        if threshold == 0
        else select_refinement(shared.coarse, shared.fine, threshold=threshold)
    )
    precision = np.full((2, 5), 8, np.uint8) if threshold == 0 else selected.precision
    weights = rng.integers(-127, 128, (2, 256, 130), dtype=np.int16).astype(np.int8)
    weights[1, :, 128:] = 0
    result, work = multiply(selected.codes, weights, threshold=threshold)
    oracle = (selected.codes.astype(np.float64) @ weights.astype(np.float64)).astype(
        np.int32
    )
    record = dict(
        source_codes=array_identity(selected.codes),
        source_steps=array_identity(selected.steps),
        precision_identity=array_identity(precision),
        integer_output_identity=array_identity(oracle),
        fp32_group_identity=array_identity(result),
        **work
    )
    partial, count, products = check_group(
        source,
        weights,
        shared.exponents,
        record,
        threshold=threshold,
        fixed=threshold == 0,
    )
    np.testing.assert_array_equal(partial, result * selected.steps[..., None])
    assert count == source.size and products == result.size
    wrong = deepcopy(record)
    wrong["issued_vectors"] += 5
    with pytest.raises(AssertionError):
        check_group(
            source,
            weights,
            shared.exponents,
            wrong,
            threshold=threshold,
            fixed=threshold == 0,
        )
    with pytest.raises(AssertionError):
        check_group(
            source,
            weights,
            shared.exponents + 1,
            record,
            threshold=threshold,
            fixed=threshold == 0,
        )
