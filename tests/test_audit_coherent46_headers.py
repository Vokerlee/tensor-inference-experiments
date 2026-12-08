"""Reject dropped raw products, zero regions and invented observer/storage work."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from audit_coherent46_headers import audit


def sample(
    directory,
    *,
    active=False,
    sum_aware=False,
    mutation=None,
    format=None,
    ordered=False,
    rowwise=False,
    reconstruct=False,
    components=False,
):
    ordered = ordered or rowwise
    # Independent one-element geometry: 16 real coordinates and 10 conjugate pairs.
    coordinates = [(i, j) for i in (0, 1, 2, 5) for j in (0, 1, 2, 5)]
    coordinates += [(i, 3) for i in (0, 1, 2, 5)]
    coordinates += [(3, j) for j in range(6)]
    coordinates.sort()
    count = (36 if reconstruct else 46) if active else 0
    work = dict(
        issued_vectors=count,
        fixed_return_vectors=count,
        valid_macs=count,
        valid_lhs_bytes=count,
        weight_contexts=count,
        programmed_weight_payload_bytes=count,
        padded_argument_bytes=256 * count,
        fixed_fp32_return_bytes=512 * count,
        padded_product_slots=32768 * count,
        peak_complex_coordinate_bytes=288,
        peak_complex_spatial_bytes=128,
        retained_plane_bytes=416,
        peak_inverse_intermediate_bytes=192,
        peak_transformed_source_bytes=288,
        peak_encoded_source_bytes=150,
        prepared_bank_payload_bytes=150,
        peak_oracle_raw_dot_bytes=12,
        current_range_values=36,
        observer_scalar_additions=10 * sum_aware,
        observer_scalar_absolute_values=36 + 10 * sum_aware,
        observer_scalar_maximum_comparisons=10 + 10 * sum_aware,
        integer_code_sum_additions=10,
        source_code_values=46,
        source_scale_values=26,
        scalar_divisions=36,
        scalar_roundings=36,
        scalar_scale_multiplies=104,
        integer_recombine_scalar_additions=30,
        scalar_complex_accumulations=36,
        conjugate_scalar_assignments=20,
        conjugate_scalar_negations=10,
        policy_matrix_products=0,
    )
    guard = "sum-aware" if sum_aware else "fixed-half"
    source, panel = [], []
    for i, j in coordinates:
        pieces = 1 if i in (0, 1, 2, 5) and j in (0, 1, 2, 5) else 3
        source.append(
            dict(
                coordinate=[i, j],
                codes=dict(shape=[pieces, 1, 1]),
                steps=dict(shape=[1]),
                code_support=[[active] for _ in range(pieces)],
            )
        )
        panel.append(
            dict(
                coordinate=[i, j],
                weight_support=[True] * pieces,
                issued_vectors_by_piece=[int(active)] * pieces,
            )
        )
        if reconstruct and pieces == 3:
            source[-1]["reconstructed_rows"] = [active]
            panel[-1]["issued_vectors_by_piece"][2] = 0
    group = dict(
        channel_start=0,
        source_guard=guard,
        weight_guard="fixed-half",
        source_identity=dict(shape=[6, 6, 1, 1]),
        orbits=source,
        panels=[dict(panel_start=0, orbits=panel)],
    )
    records = [
        dict(
            case="coherent",
            layer="one",
            batch_start=0,
            locations_yx=[[0, 0]],
            groups=[group],
        )
    ]
    call = dict(
        layer="one", input_shape=[1, 1, 4, 4], output_shape=[1, 1, 4, 4], work=work
    )
    case = dict(
        case="coherent",
        status="complete",
        coherent46_guards=dict(source=guard, weight="fixed-half"),
        calls=[call],
    )
    if reconstruct:
        case["complex_product_reconstruction"] = "equal-coded-rows"
        work.update(
            equality_scalar_comparisons=10,
            equality_reduction_operations=0,
            equality_candidate_rows=10 * active,
            elided_third_vectors=10 * active,
            peak_equality_flag_bytes=10,
            peak_equality_comparison_temporary_bytes=1,
            integer_recombine_scalar_additions=30 - 10 * active,
        )
    if format is not None:
        width = 4 if format == "fp32" else 2
        planes = 12 if ordered else 36
        owned = planes * width + 4 + (4 if format == "bf16" else 0)
        case.update(
            coordinate_state_format=format,
            coordinate_inverse_layout="ordered-column-rows"
            if rowwise
            else "ordered-column"
            if ordered
            else "packed-column",
        )
        if ordered:
            case.update(
                consumer_execution_order="panel,column,K,orbit,piece,row",
                consumer_column_order=[0, 1, 2, 3, 5],
            )
        if rowwise:
            case["inverse_region_order"] = "one-row-at-a-time"
        work.update(
            peak_complex_coordinate_bytes=0,
            peak_complex_spatial_bytes=0,
            peak_inverse_intermediate_bytes=0,
            peak_coordinate_accumulator_bytes=planes * width,
            peak_coordinate_owned_bytes=owned,
            peak_inverse_column_bytes=0 if ordered else 48,
            peak_inverse_vertical_bytes=32 if ordered else 96,
            peak_internal_result_workspace_bytes=owned + (96 if ordered else 160),
            retained_plane_bytes=planes * width + 64,
            scalar_scale_multiplies=72,
            scalar_complex_accumulations=0,
            conjugate_scalar_assignments=0,
            conjugate_scalar_negations=0,
            coordinate_state_read_bytes=72 * width,
            coordinate_state_write_bytes=36 * width,
            coordinate_state_initialization_bytes=36 * width,
            coordinate_state_to_fp32_values=72 * int(format != "fp32"),
            coordinate_fp32_to_state_values=36 * int(format != "fp32"),
            coordinate_state_admission_values=36 * int(format != "fp32"),
            packed_inverse_scalar_additions=140,
            packed_inverse_scalar_assignments=40,
            packed_inverse_scalar_negations=1,
        )
    if components:
        case["complex_product_layout"] = group["product_layout"] = (
            "packed-components-v1"
        )
        for source_orbit, weight_orbit in zip(source, panel, strict=True):
            selected = len(weight_orbit["weight_support"]) == 3
            layout = "packed-components" if selected else "karatsuba"
            source_orbit.update(product_layout=layout, physical_k=2 if selected else 1)
            weight_orbit.update(
                product_layout=layout,
                logical_weight_support=weight_orbit["weight_support"].copy(),
            )
            if selected:
                source_orbit["physical_codes"] = dict(
                    dtype="|i1", shape=[1, 2], sha256="0" * 64
                )
                weight_orbit.update(
                    weight_support=[True, True],
                    issued_vectors_by_piece=[int(active)] * 2,
                )
        count = 36 * active
        work.update(
            issued_vectors=count,
            fixed_return_vectors=count,
            valid_macs=56 * active,
            valid_lhs_bytes=56 * active,
            weight_contexts=count,
            programmed_weight_payload_bytes=56 * active,
            padded_argument_bytes=256 * count,
            fixed_fp32_return_bytes=512 * count,
            padded_product_slots=32768 * count,
            peak_encoded_source_bytes=140,
            prepared_bank_payload_bytes=160,
            peak_oracle_raw_dot_bytes=8,
            peak_source_packing_transient_bytes=5,
            source_packing_scalar_assignments=20,
            integer_recombine_scalar_additions=0,
        )
        pair = next(o for o in source if "physical_codes" in o)
        physical = next(o for o in panel if len(o["weight_support"]) == 2)
        if mutation == "packed-k":
            pair["physical_k"] = 1
        elif mutation == "packed-share":
            pair["physical_codes"]["shape"] = [2, 1, 2]
        elif mutation == "packed-bank":
            physical["weight_support"] = [True, True, True]
        elif mutation == "packed-mode":
            physical["logical_weight_support"][-1] = False
        elif mutation == "packed-third-count":
            physical["issued_vectors_by_piece"].append(0)
        elif mutation == "packed-undeclared":
            del case["complex_product_layout"]
        elif mutation == "packed-transient":
            work["peak_source_packing_transient_bytes"] = 0
        elif mutation == "packed-observer":
            work["source_code_values"] -= 10
    if mutation in (
        "coordinate_state_read_bytes",
        "coordinate_state_initialization_bytes",
        "coordinate_fp32_to_state_values",
        "peak_inverse_vertical_bytes",
        "peak_internal_result_workspace_bytes",
        "packed_inverse_scalar_additions",
    ):
        work[mutation] -= 1
    elif mutation == "format":
        case["coordinate_state_format"] = "int16"
    elif mutation == "column-order":
        case["consumer_column_order"] = [0, 1, 2, 5, 3]
    elif mutation == "wide-copy":
        work["peak_complex_coordinate_bytes"] = 288
    elif mutation == "missing":
        records.clear()
    elif mutation == "duplicate":
        records.append(deepcopy(records[0]))
    elif mutation == "orbit":
        group["orbits"][-1] = deepcopy(group["orbits"][0])
    elif mutation == "third-return":
        panel[3]["issued_vectors_by_piece"] = [0, 0]
    elif mutation == "panel":
        group["panels"].clear()
    elif mutation == "K":
        group["channel_start"] = 128
    elif mutation == "guard":
        group["source_guard"] = "sum-aware" if not sum_aware else "fixed-half"
    elif mutation == "support":
        source[0]["code_support"] = [[1]]
    elif mutation == "scalar":
        work["observer_scalar_additions"] += 1
    elif mutation == "state":
        work["retained_plane_bytes"] = 288
    elif mutation == "encoded":
        work["peak_encoded_source_bytes"] -= 10
    elif mutation == "issues":
        work["issued_vectors"] += 1
    path = directory / "report.json"
    header = directory / "headers.jsonl.gz"
    header.write_bytes(
        gzip.compress("".join(json.dumps(r) + "\n" for r in records).encode())
    )
    path.write_text(
        json.dumps(
            dict(
                status="complete",
                settings=dict(regions_per_batch=1),
                cases=[case],
                headers=header.name,
                headers_sha256=digest(header),
            )
        )
    )
    return path


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("sum_aware", [False, True])
def test_all_46_products_or_zero_work_remain_accounted(tmp_path, active, sum_aware):
    totals = audit(sample(tmp_path, active=active, sum_aware=sum_aware))["cases"][
        "coherent"
    ]["totals"]
    assert totals["array_vectors"] == (46 if active else 0)


@pytest.mark.parametrize("active", [False, True])
def test_independent_packed_components_pay_two_double_k_products(tmp_path, active):
    totals = audit(sample(tmp_path, active=active, components=True))["cases"][
        "coherent"
    ]["totals"]
    assert totals["array_vectors"] == 36 * active
    assert totals["valid_macs"] == 56 * active


@pytest.mark.parametrize(
    "mutation",
    [
        "packed-k",
        "packed-share",
        "packed-bank",
        "packed-mode",
        "packed-third-count",
        "packed-undeclared",
        "packed-transient",
        "packed-observer",
    ],
)
def test_packed_family_cannot_hide_work_or_duplicate_shared_source(tmp_path, mutation):
    with pytest.raises(ValueError):
        audit(sample(tmp_path, active=True, components=True, mutation=mutation))


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "orbit",
        "third-return",
        "panel",
        "K",
        "guard",
        "support",
        "scalar",
        "state",
        "encoded",
        "issues",
    ],
)
def test_incomplete_or_invented_evidence_rejects(tmp_path, mutation):
    with pytest.raises(ValueError):
        audit(sample(tmp_path, mutation=mutation))


def test_compressed_report_reads_its_existing_header_without_restoring_copies(tmp_path):
    path = sample(tmp_path)
    expected = audit(path)
    compressed = path.with_suffix(".json.gz")
    compressed.write_bytes(gzip.compress(path.read_bytes()))
    path.unlink()
    result = audit(compressed)
    assert result["cases"] == expected["cases"]
    assert result["headers_sha256"] == expected["headers_sha256"]
    assert result["report_sha256"] == digest(compressed)


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize(
    "ordered,rowwise", [(False, False), (True, False), (True, True)]
)
def test_packed_typed_arrays_and_all_raw_returns_are_charged(
    tmp_path, format, active, ordered, rowwise
):
    assert audit(
        sample(tmp_path, active=active, format=format, ordered=ordered, rowwise=rowwise)
    )["cases"]["coherent"]["totals"]["array_vectors"] == (46 if active else 0)


@pytest.mark.parametrize(
    "mutation",
    [
        "coordinate_state_read_bytes",
        "coordinate_state_initialization_bytes",
        "coordinate_fp32_to_state_values",
        "peak_inverse_vertical_bytes",
        "peak_internal_result_workspace_bytes",
        "packed_inverse_scalar_additions",
        "format",
        "wide-copy",
    ],
)
@pytest.mark.parametrize("ordered", [False, True])
def test_packed_state_cannot_hide_work_or_materialization(tmp_path, mutation, ordered):
    with pytest.raises(ValueError):
        audit(sample(tmp_path, format="fp16", mutation=mutation, ordered=ordered))


def test_ordered_column_descriptor_cannot_reassociate_the_inverse(tmp_path):
    with pytest.raises(ValueError):
        audit(sample(tmp_path, format="fp16", ordered=True, mutation="column-order"))
