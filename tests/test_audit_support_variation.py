"""Distinguish changing numeric grids from changing support decisions."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from audit_support_variation import compare_report


def sample(directory, *, change=False, duplicate=False, missing=False):
    group = dict(
        channel_start=0,
        codes="first",
        steps="alpha",
        code_coordinate_active=[[True] * 4 for _ in range(16)],
        pre_return_panels=[dict(panel_start=0, weight_coordinate_active=[True] * 16)],
    )
    other = deepcopy(group)
    other.update(codes="second", steps="beta")
    if change:
        other["code_coordinate_active"][0][0] = False
    records = [dict(operator=0, groups=[group]), dict(operator=1, groups=[other])]
    if duplicate:
        records.append(records[0])
    if missing:
        records.pop()
    headers = directory / "headers.jsonl.gz"
    headers.write_bytes(
        gzip.compress("".join(json.dumps(r) + "\n" for r in records).encode())
    )
    report = directory / "report.json"
    report.write_text(
        json.dumps(
            dict(
                status="complete",
                axis="row",
                headers=headers.name,
                headers_sha256=digest(headers),
                operators=[
                    dict(
                        layer="one",
                        capture=c,
                        shape=[1, 32, 6, 6],
                        weight_fp32_sha256="same",
                    )
                    for c in (0, 1)
                ],
            )
        )
    )
    return report


def test_numeric_grid_changes_do_not_imply_support_changes(tmp_path):
    row = compare_report(sample(tmp_path))[0]
    assert row["source_support_bits"] == 64
    assert row["changed_source_support_bits"] == row["changed_eligibility_rows"] == 0
    assert row["changed_code_groups"] == row["changed_scale_groups"] == 1
    row = compare_report(sample(tmp_path, change=True))[0]
    assert row["changed_source_support_bits"] == row["changed_eligibility_rows"] == 1


@pytest.mark.parametrize("mutation", ["duplicate", "missing"])
def test_incomplete_or_duplicate_captures_cannot_support_a_static_claim(
    tmp_path, mutation
):
    with pytest.raises(ValueError):
        compare_report(sample(tmp_path, **{mutation: True}))
