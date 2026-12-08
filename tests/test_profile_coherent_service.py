"""Do not confuse aggregate bounds, zero synthesis or inverse scheduling."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_update_service import Contract
from profile_coherent_service import demand, inverse_bound, program


def test_current_header_support_is_intersected_per_real_product():
    source = dict(
        coordinate=[3, 0], code_support=[[True, False], [False, True], [True, True]]
    )
    rhs = dict(coordinate=[3, 0], weight_support=[True, True, False])
    record = dict(
        groups=[dict(orbits=[source], panels=[dict(panel_start=0, orbits=[rhs])])]
    )
    assert program(record, 0) == ((((True, False), (False, True), (False, False)),),)
    rhs["coordinate"] = [3, 1]
    with pytest.raises(ValueError):
        program(record, 0)


def test_packed_header_requires_explicit_shared_source_and_two_physical_forms():
    source = dict(
        coordinate=[3, 0],
        code_support=[[True, False], [False, True], [True, True]],
        product_layout="packed-components",
    )
    rhs = dict(
        coordinate=[3, 0],
        weight_support=[True, True],
        product_layout="packed-components",
    )
    group = dict(
        product_layout="packed-components-v1",
        orbits=[source],
        panels=[dict(panel_start=0, orbits=[rhs])],
    )
    record = dict(groups=[group])
    assert program(record, 0) == ((((True, True), (True, True)),),)
    del group["product_layout"]
    with pytest.raises(ValueError):
        program(record, 0)
    group["product_layout"] = "packed-components-v1"
    rhs["weight_support"] = [True, True, True]
    with pytest.raises(ValueError):
        program(record, 0)


def test_aggregate_bound_keeps_inverse_copies_signs_and_final_widening():
    # One dense full group:46returns,36statevalues,140inverseadds peroutput.
    work = dict(
        issued_vectors=46,
        coordinate_state_write_bytes=36 * 128 * 2,
        coordinate_state_initialization_bytes=36 * 128 * 2,
        coordinate_state_to_fp32_values=72 * 128,
        coordinate_fp32_to_state_values=36 * 128,
        scalar_scale_multiplies=72 * 128,
        integer_recombine_scalar_additions=30 * 128,
        packed_inverse_scalar_additions=140 * 128,
        packed_inverse_scalar_assignments=40 * 128,
        packed_inverse_scalar_negations=128,
    )
    case = dict(
        case="one",
        coordinate_state_format="fp16",
        calls=[dict(work=work)],
        vs_native={},
    )
    result = demand(case)
    assert result["ideal_global128_arithmetic_vectors"] == 319
    assert result["ideal_global128_conversion_vectors"] == 108
    assert result["state_initialization_write_bytes"] == 9216
    assert result["arithmetic_vectors_per_array_interval"] == 319 / 46


def test_inverse_bound_is_resource_only_and_conversion_sharing_is_explicit():
    separate = inverse_bound(2, "fp16", Contract(arithmetic_vectors=4))
    shared = inverse_bound(
        2, "fp16", Contract(arithmetic_vectors=4, conversion_vectors=None)
    )
    assert separate["resource_minimum_slots"] == 91
    assert shared["resource_minimum_slots"] == 109
    assert shared["state_read_vectors"] == 72
    assert (
        separate["arithmetic_vector_operations"]
        == shared["arithmetic_vector_operations"]
        == 362
    )
    with pytest.raises(ValueError):
        inverse_bound(0, "fp16", Contract())
