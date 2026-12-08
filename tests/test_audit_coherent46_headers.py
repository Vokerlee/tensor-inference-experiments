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


def sample(directory, *, active=False, sum_aware=False, mutation=None):
    # Independent one-element geometry: 16 real coordinates and 10 conjugate pairs.
    coordinates = [(i, j) for i in (0, 1, 2, 5) for j in (0, 1, 2, 5)]
    coordinates += [(i, 3) for i in (0, 1, 2, 5)]
    coordinates += [(3, j) for j in range(6)]
    coordinates.sort()
    count = 46 if active else 0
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
    if mutation == "missing":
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
