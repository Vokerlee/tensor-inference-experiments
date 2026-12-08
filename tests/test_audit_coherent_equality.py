"""Independent issue conservation and rejection of forged/undeclared flags."""

import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from audit_coherent46_headers import audit
from test_audit_coherent46_headers import sample


@pytest.mark.parametrize("active", [False, True])
def test_equal_row_issues_and_detector_costs_are_audited(tmp_path, active):
    report = sample(
        tmp_path, active=active, format="fp16", rowwise=True, reconstruct=True
    )
    totals = audit(report)["cases"]["coherent"]["totals"]
    assert totals["array_vectors"] == 36 * active
    assert totals["elided_third_vectors"] == 10 * active
    assert totals["recombination_saved_scalar_additions"] == 10 * active


@pytest.mark.parametrize(
    "mutation",
    [
        "untyped",
        "shape",
        "real",
        "undeclared",
        "missing-work",
        "invented-save",
        "invalid-support",
    ],
)
def test_forged_reconstruction_metadata_and_work_reject(tmp_path, mutation):
    path = sample(tmp_path, active=True, format="fp16", rowwise=True, reconstruct=True)
    report = json.loads(path.read_text())
    header = path.parent / report["headers"]
    with gzip.open(header, "rt") as stream:
        records = [json.loads(line) for line in stream]
    source = records[0]["groups"][0]["orbits"]
    orbit = next(o for o in source if "reconstructed_rows" in o)
    if mutation == "untyped":
        orbit["reconstructed_rows"] = [1]
    elif mutation == "shape":
        orbit["reconstructed_rows"] = [True, False]
    elif mutation == "real":
        next(o for o in source if len(o["code_support"]) == 1)["reconstructed_rows"] = [
            True
        ]
    elif mutation == "undeclared":
        report["cases"][0].pop("complex_product_reconstruction")
    elif mutation == "missing-work":
        report["cases"][0]["calls"][0]["work"]["equality_scalar_comparisons"] -= 1
    elif mutation == "invented-save":
        report["cases"][0]["calls"][0]["work"]["elided_third_vectors"] += 1
    else:
        orbit["code_support"][0] = [False]
    with gzip.open(header, "wt") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    report["headers_sha256"] = digest(header)
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        audit(path)


@pytest.mark.parametrize("bad", [False, True, "missing-group", "untyped-group"])
def test_signed_case_requires_matching_typed_group_declaration(tmp_path, bad):
    path = sample(tmp_path, active=True, format="fp16", rowwise=True)
    report = json.loads(path.read_text())
    header = path.parent / report["headers"]
    with gzip.open(header, "rt") as stream:
        records = [json.loads(line) for line in stream]
    report["cases"][0]["complex_karatsuba_sign"] = -1 if bad is not True else 0
    if bad != "missing-group":
        records[0]["groups"][0]["karatsuba_sign"] = (
            True if bad == "untyped-group" else -1
        )
    with gzip.open(header, "wt") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    report["headers_sha256"] = digest(header)
    path.write_text(json.dumps(report))
    if bad is False:
        assert audit(path)["cases"]["coherent"]["totals"]["array_vectors"] == 46
    else:
        with pytest.raises(ValueError):
            audit(path)
