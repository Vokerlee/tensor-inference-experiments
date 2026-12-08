"""Independent packet admission, cohort accounting and incomplete-trace rejection."""

import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from packed_inverse_packets import screen
from packed_inverse_traffic import (
    GRID_KEYS,
    add_context,
    audit,
    expected_admission,
    global_rows,
)


@pytest.mark.parametrize("channels", [32, 64, 128, 256])
def test_closed_form_admission_matches_integer_packet_and_bank_screen(channels):
    active = np.array([[bool(mask & (1 << i)) for mask in range(16)] for i in range(4)])
    codes = np.broadcast_to(active[..., None], (4, 16, channels)).astype(np.int32)
    for mode in range(3):
        for outlier in range(4):
            measured = screen(codes, np.full(16, mode), np.full(16, outlier))
            expected = [
                expected_admission(active[:, row].tolist(), mode, outlier, channels)
                for row in range(16)
            ]
            assert expected == measured["admitted"]


def test_tile_major_batches_merge_into_region_major_cohorts_without_lost_rows():
    # Two distinct native batches become one hypothetical larger cohort.
    first = global_rows(0, 4, range(16))
    second = global_rows(4, 4, range(16))
    assert sorted(np.concatenate((first, second)).tolist()) == list(range(32))
    scenarios = {16: {}, 32: {}}
    parts = ((0, 1, 0, 128), (2, 1, 0, 128))
    totals = [
        add_context(scenarios, ("layer", 0, 0, 0), parts, range(16), 4, start, 128)
        for start in (0, 4)
    ]
    assert sorted(scenarios[16].values()) == [16, 16]
    assert list(scenarios[32].values()) == [32]
    assert sum(t["valid_mac_slots"] for t in totals) == 32 * 256 * 128
    assert sum(t["materialized_pair_extra_bytes"] for t in totals) == 32 * 256 * 2
    for rows in ([0, 0], [-1], [16]):
        with pytest.raises(ValueError, match="unique tile-major"):
            global_rows(0, 4, rows)


def write_campaign(directory, records, cases):
    headers = directory / "headers.jsonl.gz"
    headers.write_bytes(
        gzip.compress("".join(json.dumps(r) + "\n" for r in records).encode())
    )
    path = directory / "report.json"
    path.write_text(
        json.dumps(
            dict(
                status="complete",
                settings=dict(regions_per_batch=4),
                cases=cases,
                headers=headers.name,
                headers_sha256=digest(headers),
            )
        )
    )
    return path


def complete_zero_campaign(directory):
    # A fully-zero batch must still be present, even though its issue count is zero.
    group = {key: 0 for key in GRID_KEYS}
    group["channel_start"] = 0
    case = dict(
        case="isolated-fixed1-spatial",
        calls=[
            dict(
                layer="zero",
                input_shape=[1, 128, 8, 8],
                output_shape=[1, 128, 8, 8],
            )
        ],
    )
    record = dict(
        case=case["case"],
        layer="zero",
        batch_start=0,
        locations_yx=[[0, 0], [0, 4], [4, 0], [4, 4]],
        groups=[group],
    )
    return write_campaign(directory, [record], [case]), record, case


def test_missing_zero_work_region_is_rejected_despite_matching_zero_issues(tmp_path):
    path, record, case = complete_zero_campaign(tmp_path)
    assert audit(path) == {}
    path = write_campaign(tmp_path, [], [case])
    with pytest.raises(ValueError, match="complete decoder case/layer/region"):
        audit(path)
    path = write_campaign(tmp_path, [record, record], [case])
    with pytest.raises(ValueError, match="duplicate decoder region"):
        audit(path)


def test_hash_and_out_of_geometry_regions_cannot_be_trusted(tmp_path):
    path, record, case = complete_zero_campaign(tmp_path)
    (tmp_path / "headers.jsonl.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="container changed"):
        audit(path)
    record["batch_start"] = 4
    record["locations_yx"] = []
    path = write_campaign(tmp_path, [record], [case])
    with pytest.raises(ValueError, match="region geometry"):
        audit(path)
