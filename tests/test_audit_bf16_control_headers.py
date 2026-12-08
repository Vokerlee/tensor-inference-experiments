"""Zero-work coverage and falsified state/issue evidence must not pass."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from audit_bf16_control_headers import audit


def sample(directory, mutation=None):
    work = dict(
        issued_vectors=0,
        fixed_return_vectors=0,
        valid_macs=0,
        valid_lhs_bytes=0,
        weight_contexts=0,
        programmed_weight_payload_bytes=0,
        padded_argument_bytes=0,
        fixed_fp32_return_bytes=0,
        peak_coordinate_accumulator_bytes=18432,
        peak_spatial_result_bytes=8192,
        retained_plane_bytes=26624,
    )
    call = dict(
        layer="zero", input_shape=[1, 128, 4, 4], output_shape=[1, 128, 4, 4], work=work
    )
    case = dict(case="bf16-f4", status="complete", bf16_method="f4", calls=[call])
    group = dict(
        channel_start=0,
        source_identity=dict(shape=[36, 1, 128]),
        source_coordinate_active=[[False] for _ in range(36)],
        panels=[
            dict(
                panel_start=0,
                weight_coordinate_active=[True] * 36,
                issued_vectors_by_plane=[0] * 36,
            )
        ],
    )
    records = [
        dict(
            case="bf16-f4",
            layer="zero",
            batch_start=0,
            locations_yx=[[0, 0]],
            groups=[group],
        )
    ]
    if mutation == "missing":
        records = []
    elif mutation == "duplicate":
        records.append(deepcopy(records[0]))
    elif mutation == "issued":
        work["issued_vectors"] = 1
    elif mutation == "state":
        work["retained_plane_bytes"] = 12288
    elif mutation == "support":
        group["source_coordinate_active"][0][0] = True
    elif mutation == "K":
        group["channel_start"] = 128
    elif mutation == "N":
        group["panels"] = []
    headers = directory / "headers.jsonl.gz"
    headers.write_bytes(
        gzip.compress("".join(json.dumps(r) + "\n" for r in records).encode())
    )
    path = directory / "report.json"
    path.write_text(
        json.dumps(
            dict(
                status="complete",
                settings=dict(regions_per_batch=1),
                cases=[case],
                headers=headers.name,
                headers_sha256=digest(headers),
            )
        )
    )
    return path


def test_zero_work_is_a_complete_record_with_real_coordinate_storage(tmp_path):
    total = audit(sample(tmp_path))["cases"]["bf16-f4"]["totals"]
    assert all(v == 0 for v in total.values())


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "issued", "state", "support", "K", "N"]
)
def test_incomplete_or_fabricated_evidence_rejects(tmp_path, mutation):
    with pytest.raises(ValueError):
        audit(sample(tmp_path, mutation))


@pytest.mark.parametrize("method,planes", [("classic-f4", 36), ("quadratic-f4", 49)])
def test_integer_controls_have_k256_groups_and_one_byte_operand_events(
    tmp_path, method, planes
):
    path = sample(tmp_path)
    report = json.loads(path.read_text())
    case = report["cases"][0]
    case.pop("bf16_method")
    case["f4_integer_method"] = method
    case["calls"][0]["input_shape"][1] = 384
    work = case["calls"][0]["work"]
    work["peak_coordinate_accumulator_bytes"] = 4 * planes * 128
    work["retained_plane_bytes"] = 4 * (planes + 16) * 128
    header = path.parent / report["headers"]
    record = dict(
        case=case["case"],
        layer="zero",
        batch_start=0,
        locations_yx=[[0, 0]],
        groups=[
            dict(
                channel_start=first,
                source_identity=dict(shape=[planes, 1, k]),
                code_coordinate_active=[[False] for _ in range(planes)],
                panels=[
                    dict(
                        panel_start=0,
                        weight_coordinate_active=[True] * planes,
                        issued_vectors_by_plane=[0] * planes,
                    )
                ],
            )
            for first, k in ((0, 256), (256, 128))
        ],
    )
    header.write_bytes(gzip.compress((json.dumps(record) + "\n").encode()))
    report["headers_sha256"] = digest(header)
    path.write_text(json.dumps(report))
    assert audit(path)["cases"][case["case"]]["totals"]["array_vectors"] == 0
    record["groups"][1]["channel_start"] = 128
    header.write_bytes(gzip.compress((json.dumps(record) + "\n").encode()))
    report["headers_sha256"] = digest(header)
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="K blocks"):
        audit(path)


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


@pytest.mark.parametrize("mutation", [None, "format", "read", "widen", "scratch"])
def test_narrow_column_state_bytes_and_conversion_work_are_not_fp32_fictions(
    tmp_path, mutation
):
    path = sample(tmp_path)
    report = json.loads(path.read_text())
    case = report["cases"][0]
    case.pop("bf16_method")
    case.update(
        f4_integer_method="quadratic-f4",
        coordinate_state_format="fp16",
        coordinate_inverse_layout="column",
    )
    work = case["calls"][0]["work"]
    work.update(
        peak_coordinate_accumulator_bytes=12544,
        peak_spatial_result_bytes=8192,
        retained_plane_bytes=20736,
        peak_coordinate_storage_working_bytes=13056,
        peak_inverse_column_bytes=3584,
        peak_inverse_vertical_bytes=14336,
        peak_internal_result_workspace_bytes=35584,
        coordinate_state_read_bytes=25088,
        coordinate_state_write_bytes=12544,
        coordinate_state_to_fp32_values=12544,
        coordinate_fp32_to_state_values=6272,
        coordinate_state_admission_values=6272,
        coordinate_state_initialization_bytes=12544,
        column_inverse_scalar_additions=19712,
    )
    header = path.parent / report["headers"]
    with gzip.open(header, "rt") as stream:
        record = json.loads(stream.read())
    group = record["groups"][0]
    group.pop("source_coordinate_active")
    group["source_identity"]["shape"] = [49, 1, 128]
    group["code_coordinate_active"] = [[False] for _ in range(49)]
    group["panels"][0].update(
        weight_coordinate_active=[True] * 49, issued_vectors_by_plane=[0] * 49
    )
    if mutation == "format":
        case["coordinate_state_format"] = "fp32"
    elif mutation == "read":
        work["coordinate_state_read_bytes"] = 0
    elif mutation == "widen":
        work["peak_inverse_materialized_widen_bytes"] = 25088
    elif mutation == "scratch":
        work["peak_coordinate_storage_working_bytes"] = 12544
    header.write_bytes(gzip.compress((json.dumps(record) + "\n").encode()))
    report["headers_sha256"] = digest(header)
    path.write_text(json.dumps(report))
    if mutation is None:
        assert audit(path)["cases"][case["case"]]["totals"]["array_vectors"] == 0
    else:
        with pytest.raises(ValueError):
            audit(path)
