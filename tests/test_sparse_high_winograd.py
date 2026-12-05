from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sparse_high_winograd import (
    compile_column_ell,
    evaluate,
    prepare,
    read_obligations,
    vector_correction,
)
from spatial_digit_execution import evaluate as matrix_evaluate


def test_column_slots_and_packet_preserve_partial_panel():
    high = np.array([[2, 0, 3], [0, -1, 0], [1, 0, 0]], np.int8)
    program = compile_column_ell(high)
    source = np.array([[508, -508, 7], [0, 0, 1]], np.int32)
    output = vector_correction(source, program)
    assert np.array_equal(output, source.astype(np.int64) @ high.astype(np.int64))
    assert program.steps == 2 and program.nonzeros == 4
    assert program.indices.dtype == np.uint8 and program.values.dtype == np.int8
    assert program.indices.shape == (2, 128)
    assert not program.values[:, 3:].any()
    packet = program.to_bytes()
    assert struct.unpack_from("<HH", packet) == (2, 3)
    assert len(packet) == program.payload_bytes == 516


def test_broadcast_and_bank_conflicts_are_distinct_obligations():
    high = np.zeros((8, 4), np.int8)
    high[0, :3] = 1
    high[4, 3] = 1
    program = compile_column_ell(high)
    assert read_obligations(program, 4, multicast=True) == dict(
        read_rounds=2, scalar_words=2
    )
    assert read_obligations(program, 4, multicast=False) == dict(
        read_rounds=4, scalar_words=4
    )
    assert read_obligations(program, 8, multicast=True) == dict(
        read_rounds=1, scalar_words=2
    )


def test_zero_program_has_no_work_and_an_explicit_empty_header():
    program = compile_column_ell(np.zeros((1, 1), np.int8))
    assert program.to_bytes() == struct.pack("<HH", 0, 1)
    assert vector_correction(np.zeros((3, 1), np.int32), program).shape == (3, 1)
    assert read_obligations(program, 1, multicast=False) == dict(
        read_rounds=0, scalar_words=0
    )


@pytest.mark.parametrize("limit", [None, 0, 1, 2, 8, 256])
def test_complete_integer_outputs_and_original_fallbacks_are_preserved(limit):
    rng = np.random.default_rng(20261205)
    source = rng.integers(-127, 128, (3, 256, 4, 4), dtype=np.int16).astype(np.int8)
    source[0] = 127
    source[2] = 0
    weight = rng.integers(-127, 128, (7, 256, 3, 3), dtype=np.int16).astype(np.int8)
    prepared = prepare(weight)
    expected, old = matrix_evaluate(source, prepared.matrix)
    result, work = evaluate(source, prepared, degree_limit=limit)
    assert np.array_equal(result, expected)
    assert (
        work["fast_rows"] == old["fast_rows"]
        and work["fallback_rows"] == old["fallback_rows"]
    )
    assert (
        work["issued_vectors"] + work["removed_high_matrix_vectors"]
        == old["issued_vectors"]
    )
    if limit is None:
        assert not np.array(work["digit_pair_vectors"])[:, 1].any()
        assert sum(p["sparse_vector_steps"] for p in work["planes"]) > 0
    if limit == 0:
        assert work["issued_vectors"] == old["issued_vectors"]


def test_dense_high_column_padding_is_charged_at_physical_width():
    source = np.full((1, 256, 4, 4), 127, np.int8)
    weight = np.full((1, 256, 3, 3), 90, np.int8)
    result, work = evaluate(source, prepare(weight), degree_limit=None)
    assert np.all(result == 9 * 127 * 90 * 256)
    active = [p for p in work["planes"] if p["active_rows"] and p["admitted"]]
    assert len(active) == 1 and active[0]["degree"] == 256
    assert active[0]["sparse_vector_steps"] == 256
    assert active[0]["sparse_physical_lane_cells"] == 256 * 128
    assert active[0]["sparse_nonzero_scalar_products"] == 256


def test_outside_contract_and_unknown_degree_fail():
    with pytest.raises(ValueError):
        compile_column_ell(np.array([[10]], np.int8))
    program = compile_column_ell(np.ones((1, 1), np.int8))
    with pytest.raises(ValueError):
        vector_correction(np.array([[509]], np.int32), program)
    with pytest.raises(ValueError):
        read_obligations(program, 0, multicast=True)
