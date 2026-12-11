"""Check analytical support anchors and mutation rejection.

Hand-derived integer-quarter anchors check the reconstruction separately from
report comparison. The full vertex reconstruction is evaluated once per module;
synthetic reports reuse it only to exercise schema, statistic and source-binding
failures. The separate producer-versus-auditor experiment remains necessary.
These tests do not validate a rounding law, neural quality or hardware behavior.
"""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_quantization_support as auditor


@pytest.mark.parametrize(
    ("coefficients", "total", "maximum", "exact", "sparse"),
    [
        ((0, 0, 0, 0), 0, 0, 0, 0),
        ((4, 1, 0, 0), 8, 4, 20, 20),
        ((4, 4, 1, 1), 10, 4, 34, 40),
        ((16, 16, 1, 1), 9, 4, 129, 136),
    ],
)
def test_independent_analytical_support_anchors(
    coefficients, total, maximum, exact, sparse
):
    """Use closed-form answers, not replay output or the producer's fill.

    For (4, 1, 0, 0), total 8 and cap 4 allocate four quarter-units to
    each positive coefficient: 4*4 + 1*4 = 20. For (a, a, 1, 1), an
    amount 8+s with 0<=s<=8 gives exact support 8*a+s, whereas ranks
    0/1/4 give min(a*(8+s), 4*(2*a+2)). Thus (a,s)=(4,2) gives 34/40
    and (16,1) gives 129/136. Neither anchor is a full fourth moment.
    """
    assert auditor.vertex_maximum(coefficients, total, maximum) == exact
    assert auditor.sparse_ceiling(coefficients, total, maximum) == sparse


@pytest.fixture(scope="module")
def replayed():
    return auditor.replay()


@pytest.fixture
def sample(tmp_path, replayed, monkeypatch):
    """Bind only three small Git source blobs, never a repository/model copy."""
    monkeypatch.setattr(auditor, "replay", lambda: replayed)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=auditor.ROOT, text=True
    ).strip()
    snapshots = tmp_path / "executed-source"
    snapshots.mkdir()
    hashes = {}
    for name in sorted(auditor.PRODUCER_SOURCES):
        data = subprocess.check_output(
            ["git", "show", f"{revision}:scripts/{name}"], cwd=auditor.ROOT
        )
        (snapshots / name).write_bytes(data)
        hashes[name] = sha256(data).hexdigest()
    return {
        "status": "complete",
        "coefficients": [0, 1, 4],
        "variances": ["0/1", "1/4", "1/2", "3/4", "1/1"],
        "dimension": 4,
        "sparse_ranks": [0, 1, 4],
        "quantity_contract": {
            "linear_target": "sum_i d_i * v_i",
            "squared_coefficient_target": "sum_i d_i**2 * v_i",
            "full_fourth_moment_validated": False,
            "rounding_law_validated": False,
        },
        "per_case_statistics_encoding": "compact UTF-8 JSON arrays, LF per case",
        "per_case_statistics_fields": [
            "coefficients", "variance", "actual", "full", "sparse", "baseline",
            "actual_fourth", "tight_fourth", "two_table", "one_table",
        ],
        "experiments": {"commit": revision, "dirty": False},
        "source_sha256": hashes,
        "source_snapshot_directory": "executed-source",
        **deepcopy(replayed),
    }


def test_unchanged_fixture_checks_snapshots_and_available_git(sample, tmp_path):
    checked = auditor.check_report(sample, tmp_path)
    assert checked["source_validation"] == {
        "listed_snapshots_hash_matched": True,
        "original_revision_available": True,
        "original_git_blobs_checked": True,
        "transitive_dependency_closure_checked": False,
    }


@pytest.mark.parametrize("field", ["cases", "strict_improvements"])
def test_changed_counts_reject(sample, tmp_path, field):
    sample[field] += 1
    with pytest.raises(ValueError, match=f"Independent replay differs: {field}"):
        auditor.check_report(sample, tmp_path)


def test_histogram_changes_reject_even_when_total_count_is_preserved(
    sample, tmp_path
):
    histogram = sample["histograms"]["mean_reduction"]
    first, second = list(histogram)[:2]
    histogram[first] += 1
    histogram[second] -= 1
    with pytest.raises(ValueError, match="Independent replay differs: histograms"):
        auditor.check_report(sample, tmp_path)


def test_changed_witness_rejects_with_counts_and_digest_unchanged(
    sample, tmp_path
):
    sample["witnesses"]["mean_reduction"]["gap"] = "999/1"
    with pytest.raises(ValueError, match="Independent replay differs: witnesses"):
        auditor.check_report(sample, tmp_path)


def test_changed_ordered_digest_rejects(sample, tmp_path):
    key = "per_case_statistics_sha256"
    original = sample[key]
    sample[key] = ("1" if original[0] == "0" else "0") + original[1:]
    with pytest.raises(ValueError, match=f"Independent replay differs: {key}"):
        auditor.check_report(sample, tmp_path)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("status", "running"),
        ("coefficients", [False, 1, 4]),
        ("dimension", 4.0),
        ("sparse_ranks", [0, True, 4]),
        ("per_case_statistics_fields", ["variance", "coefficients"]),
    ],
)
def test_changed_or_untyped_schema_rejects(
    sample, tmp_path, field, replacement
):
    sample[field] = replacement
    with pytest.raises(ValueError, match=f"Unexpected report field: {field}"):
        auditor.check_report(sample, tmp_path)


def test_float_cannot_replace_integer_in_witness(sample, tmp_path):
    witness = sample["witnesses"]["information_gap"]
    witness["coefficients"][0] = float(witness["coefficients"][0])
    with pytest.raises(ValueError, match="Independent replay differs: witnesses"):
        auditor.check_report(sample, tmp_path)


@pytest.mark.parametrize(
    "claim", ["full_fourth_moment_validated", "rounding_law_validated"]
)
def test_unperformed_statistical_validation_cannot_be_claimed(
    sample, tmp_path, claim
):
    sample["quantity_contract"][claim] = True
    with pytest.raises(
        ValueError, match="Unexpected report field: quantity_contract"
    ):
        auditor.check_report(sample, tmp_path)


def test_changed_snapshot_rejects_with_unchanged_hashes(sample, tmp_path):
    path = tmp_path / "executed-source" / "quantization_support.py"
    path.write_bytes(path.read_bytes() + b"\n# changed fixture\n")
    with pytest.raises(ValueError, match="Recorded source snapshot mismatch"):
        auditor.check_report(sample, tmp_path)


def test_rehashed_snapshot_still_requires_matching_available_git_blob(
    sample, tmp_path
):
    name = "quantization_support.py"
    path = tmp_path / "executed-source" / name
    data = path.read_bytes() + b"\n# changed fixture\n"
    path.write_bytes(data)
    sample["source_sha256"][name] = sha256(data).hexdigest()
    with pytest.raises(ValueError, match="Recorded source Git blob mismatch"):
        auditor.check_report(sample, tmp_path)


def test_missing_original_revision_is_reported_without_claiming_git_validation(
    sample, tmp_path
):
    sample["experiments"]["commit"] = "0" * 40
    checked = auditor.check_report(sample, tmp_path)
    validation = checked["source_validation"]
    assert validation["listed_snapshots_hash_matched"] is True
    assert validation["original_revision_available"] is False
    assert validation["original_git_blobs_checked"] is False
    assert validation["transitive_dependency_closure_checked"] is False


def test_missing_revision_does_not_disable_snapshot_hash_checking(
    sample, tmp_path
):
    sample["experiments"]["commit"] = "0" * 40
    path = tmp_path / "executed-source" / "quantization_support.py"
    path.write_bytes(path.read_bytes() + b"\n# changed fixture\n")
    with pytest.raises(ValueError, match="Recorded source snapshot mismatch"):
        auditor.check_report(sample, tmp_path)
