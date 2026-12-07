from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from activation_high_correction import multiply
from array_evidence_audit import array_identity
from audit_shared_normalization import check_frontend, check_group
from opportunistic_precision import select_refinement
from shared_normalization_source import prepare


@pytest.mark.parametrize("threshold", [0, 4, 8])
def test_independent_queries_and_dense_products_match_actual_shared_receiver(threshold):
    rng = np.random.default_rng(59)
    source = rng.uniform(-20, 20, (2, 5, 256)).astype(np.float32)
    source[:, :, 0] = 50
    source[:, 1, 1:8] = -180
    prepared = prepare(source)
    selected = (
        prepared.coarse
        if threshold == 0
        else select_refinement(prepared.coarse, prepared.fine, threshold=threshold)
    )
    precision = np.full((2, 5), 8, np.uint8) if threshold == 0 else selected.precision
    weights = rng.integers(-127, 128, (2, 256, 130), dtype=np.int16).astype(np.int8)
    weights[1, :, 128:] = 0
    result, work = multiply(selected.codes, weights, threshold=threshold)
    integer = (selected.codes.astype(np.float64) @ weights.astype(np.float64)).astype(
        np.int32
    )
    record = dict(
        source_codes=array_identity(selected.codes),
        source_steps=array_identity(selected.steps),
        precision_identity=array_identity(precision),
        integer_output_identity=array_identity(integer),
        fp32_group_identity=array_identity(result),
        **work
    )
    partial, count, products = check_group(
        source,
        weights,
        prepared.coarse.steps,
        prepared.reciprocals,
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
            prepared.coarse.steps,
            prepared.reciprocals,
            wrong,
            threshold=threshold,
            fixed=threshold == 0,
        )
    with pytest.raises(AssertionError):
        check_group(
            source,
            weights,
            prepared.coarse.steps,
            np.nextafter(prepared.reciprocals, np.float32(0)),
            record,
            threshold=threshold,
            fixed=threshold == 0,
        )
    frontend = dict(
        source_identity=array_identity(source),
        coarse_scales=array_identity(prepared.coarse.steps),
        reciprocals=array_identity(prepared.reciprocals),
        carrier=array_identity(prepared.carrier),
        direct_query_words_checked=2 * source.size,
        **prepared.statistics
    )
    check_frontend(source, prepared.coarse.steps, prepared.reciprocals, frontend)
    frontend["fp32_normalization_products"] = 0
    with pytest.raises(AssertionError):
        check_frontend(source, prepared.coarse.steps, prepared.reciprocals, frontend)
