"""Reject missing zero-work regions and invented return/footprint evidence."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from audit_local_return_headers import audit


def fixture():
    work = dict(
        issued_vectors=0,
        software_integer_matmul_calls=0,
        scalar_scale_multiplies=0,
        scalar_scale_product_formations=0,
        scale_exception_fallbacks=0,
        spatial_scalar_additions=0,
        scalar_zero_synthesis=512,
    )
    call = dict(
        layer="zero",
        input_shape=[1, 128, 4, 4],
        output_shape=[1, 128, 4, 4],
        input_identity="x",
        output_identity="y",
        work=work,
    )
    baseline = dict(
        case="baseline",
        status="complete",
        output_identity="y",
        vs_native={},
        calls=[call],
    )
    local = deepcopy(baseline)
    local.update(
        case="local",
        proposed_local_aggregation=True,
        matched_replay=dict(reference="baseline"),
    )
    local["calls"][0]["work"].update(
        fixed_return_vectors=0,
        consumer_spatial_bytes=8192,
        local_prefix_bytes=4096,
        consumer_row_scratch_bytes=1024,
        retained_plane_bytes=12288,
    )
    group = dict(
        channel_start=0,
        source_identity=dict(shape=[16, 4, 128]),
        codes="q",
        steps="s",
        mode=[[2] * 4 for _ in range(4)],
        outlier=[[1] * 4 for _ in range(4)],
        mode_counts=[0, 0, 16],
        outlier_counts=[0, 16, 0, 0],
        source_sse=0,
        source_energy=0,
        code_coordinate_active=[[False] * 4 for _ in range(16)],
        packet_panels=[dict(panel_start=0, weight_coordinate_active=[True] * 16)],
    )
    record = dict(
        case="baseline",
        layer="zero",
        batch_start=0,
        locations_yx=[[0, 0]],
        groups=[group],
    )
    current = deepcopy(record)
    current["case"] = "local"
    panel = current["groups"][0].pop("packet_panels")[0]
    panel["columns"] = [
        dict(
            column=j, ordinary_array_vectors=0, returned_vectors=0, signed_alias_rows=[]
        )
        for j in range(4)
    ]
    current["groups"][0]["pre_return_panels"] = [panel]
    return [baseline, local], [record, current]


def write(directory, cases, records):
    headers = directory / "headers.jsonl.gz"
    headers.write_bytes(
        gzip.compress("".join(json.dumps(r) + "\n" for r in records).encode())
    )
    report = dict(
        status="complete",
        settings=dict(regions_per_batch=1),
        cases=cases,
        headers=headers.name,
        headers_sha256=digest(headers),
    )
    path = directory / "report.json"
    path.write_text(json.dumps(report))
    return path


def test_zero_work_is_covered_and_has_no_defined_energy_fraction(tmp_path):
    cases, records = fixture()
    path = write(tmp_path, cases, records)
    result = audit(path)["cases"]["local"]
    assert result["array_vectors"] == result["return_vectors"] == 0
    assert all(
        v is None
        for v in result["zero_added_cost_whole_energy_saving_ceilings"].values()
    )
    path_gz = path.with_suffix(".json.gz")
    path_gz.write_bytes(gzip.compress(path.read_bytes()))
    assert audit(path_gz)["cases"] == audit(path)["cases"]
    path = write(tmp_path, cases, records[:1])
    with pytest.raises(ValueError, match="complete case/layer/region"):
        audit(path)


@pytest.mark.parametrize(
    "bad", ["duplicate-case", "duplicate-layer", "return", "alias", "scratch", "scale"]
)
def test_inconsistent_evidence_rejects(tmp_path, bad):
    cases, records = fixture()
    if bad == "duplicate-case":
        cases.append(deepcopy(cases[0]))
    elif bad == "duplicate-layer":
        cases[1]["calls"].append(deepcopy(cases[1]["calls"][0]))
    elif bad == "return":
        records[1]["groups"][0]["pre_return_panels"][0]["columns"][0][
            "returned_vectors"
        ] = 1
    elif bad == "alias":
        records[1]["groups"][0]["pre_return_panels"][0]["columns"][0][
            "signed_alias_rows"
        ] = [0]
    elif bad == "scratch":
        cases[1]["calls"][0]["work"]["consumer_row_scratch_bytes"] = 4096
    else:
        cases[1]["calls"][0]["work"]["scalar_scale_product_formations"] = 1
    path = write(tmp_path, cases, records)
    with pytest.raises(ValueError):
        audit(path)


@pytest.mark.parametrize(
    "field",
    [
        None,
        "local_prefix_scalar_reads",
        "local_prefix_scalar_writes",
        "cache_scale_scalar_writes",
        "cache_raw_scalar_reads",
        "cache_raw_scalar_writes",
        "consumer_raw_scale_cache_bytes",
        "local_row_scratch_bytes",
    ],
)
def test_raw_scale_zero_work_requires_real_cache_footprint_and_zero_events(
    tmp_path, field
):
    cases, records = fixture()
    cases[1]["retirement_layout"] = "raw-scale-cache"
    work = cases[1]["calls"][0]["work"]
    work.update(
        local_prefix_bytes=2048,
        consumer_raw_scale_cache_bytes=2048,
        local_row_scratch_bytes=1024,
        local_prefix_scalar_reads=0,
        local_prefix_scalar_writes=0,
        cache_scale_scalar_writes=0,
        cache_scale_scalar_reads=0,
        cache_raw_scalar_reads=0,
        cache_raw_scalar_writes=0,
        local_scalar_additions=0,
        local_leading_scalar_negations=0,
        consumer_raw_scalar_additions=0,
        consumer_raw_scalar_negations=0,
    )
    if field:
        work[field] += 1
    path = write(tmp_path, cases, records)
    if field:
        with pytest.raises(ValueError, match="typed raw/scale"):
            audit(path)
    else:
        assert (
            audit(path)["cases"]["local"]["layers"]["zero"]["raw_scale_events"][
                "consumer_raw_scale_cache_bytes"
            ]
            == 2048
        )
