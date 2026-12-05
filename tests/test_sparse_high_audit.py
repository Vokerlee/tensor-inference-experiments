from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_sparse_high_winograd import totals
from sparse_high_audit import aggregate, direct_group, packets, panel_cost, transformed
from sparse_high_winograd import compile_column_ell, evaluate, prepare
from probe_spatial_digit_quality import dense_integer_control
from probe_spatial_affine_winograd import windows


@pytest.mark.parametrize("damage", [None, "index", "value", "padding", "header"])
def test_packet_audit_binds_all_coefficients_padding_and_header(damage):
    high = np.array([[1, 0, 0], [0, -3, 1], [2, 0, 0]], np.int8)
    program = compile_column_ell(high)
    payload = np.frombuffer(program.to_bytes(), np.uint8).copy()
    if damage == "index":
        payload[4] = 1
    elif damage == "value":
        payload[4 + 2 * 128] += 1
    elif damage == "padding":
        payload[4 + 2 * 128 + 100] = 1
    elif damage == "header":
        payload[2] = 4
    if damage:
        with pytest.raises(AssertionError):
            packets(high, payload)
    else:
        result = packets(high, payload)
        assert result == dict(
            degree=program.steps,
            nonzeros=program.nonzeros,
            payload_bytes=len(payload),
            reads=program.read_contracts,
        )


@pytest.mark.parametrize("limit", [None, 0, 1, 2, 4, 8, 256])
def test_independent_current_route_and_gather_ledger_matches_actual_execution(limit):
    rng = np.random.default_rng(814)
    regions = rng.integers(-127, 128, (1, 256, 6, 6), dtype=np.int16).astype(np.int8)
    regions[:, :, 0:4, 0:4] = 127
    weight = rng.integers(-127, 128, (5, 256, 3, 3), dtype=np.int16).astype(np.int8)
    prepared = prepare(weight)
    actual, cost = evaluate(windows(regions), prepared, degree_limit=limit)
    expected = direct_group(regions, weight)
    assert np.array_equal(actual, expected)
    left, right, direct = transformed(regions, weight)
    descriptors = [
        packets(high, np.frombuffer(program.to_bytes(), np.uint8))
        for high, program in zip(prepared.matrix.digits[1], prepared.programs)
    ]
    predicted = panel_cost(left, right, direct, descriptors, limit)
    for key, value in cost.items():
        assert value == predicted[key], key
    expected_total = aggregate([predicted])
    case = dict(
        cost,
        prepared_array_bank_bytes=predicted["prepared_array_bank_bytes"],
        prepared_ell_payload_bytes=predicted["prepared_ell_payload_bytes"],
    )
    assert totals([dict(panels=[case])]) == expected_total


def test_independent_canonical_direct_convolution_matches_existing_integer_reference():
    rng = np.random.default_rng(18)
    source = rng.integers(-127, 128, (2, 5, 6, 6), dtype=np.int16).astype(np.int8)
    weights = rng.integers(-127, 128, (3, 5, 3, 3), dtype=np.int16).astype(np.int8)
    assert np.array_equal(
        direct_group(source, weights), dense_integer_control(windows(source), weights)
    )
