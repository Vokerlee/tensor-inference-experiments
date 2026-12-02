"""Whole-model comparison rejects numerical or policy changes, not just hashes."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from activation_pilot import digest
from shared_decoder_comparison import compare, measure_streamed


def campaign(directory):
    cases = []
    for label in ("auto-r1-ipot8-r12", "auto-r1-ipot8-r12-shared-bank"):
        outputs, decisions = directory / (label + ".npz"), directory / (
            label + "-decisions.npz"
        )
        np.savez(
            outputs,
            raw=np.ones((1, 3, 2, 2), np.float32),
            images=np.ones((1, 3, 2, 2), np.uint8),
        )
        np.savez(
            decisions,
            selected_sfc46=np.array([True, False]),
            estimated_f2=np.array([1, 2], np.float32),
            estimated_sfc46=np.array([0.5, 3], np.float32),
        )
        cases.append(
            {
                "case": label,
                "status": "complete",
                "arrays": str(outputs),
                "arrays_sha256": digest(outputs),
                "calls": [
                    {
                        "layer": "conv",
                        "input_index": 0,
                        "input_shape": [1, 256, 4, 8],
                        "output_shape": [1, 129, 4, 8],
                        "decisions": decisions.name,
                        "decisions_sha256": digest(decisions),
                        "integer_partial_vectors": 220,
                        "observer": {"squares": 12},
                        "product_execution": {"selected_row_n128_windows": 220},
                    }
                ],
            }
        )
    return {"cases": cases}


def test_actual_outputs_and_policy_are_compared(tmp_path):
    checked = compare(campaign(tmp_path), tmp_path)
    assert checked[0]["policy_calls_byte_identical"] == 1
    assert checked[0]["raw_byte_identical"] and checked[0]["image_byte_identical"]


@pytest.mark.parametrize(
    "field",
    ["raw", "images", "selected_sfc46", "estimated_f2", "integer_partial_vectors"],
)
def test_changed_evidence_is_rejected_even_with_updated_container_hash(tmp_path, field):
    report = campaign(tmp_path)
    case = report["cases"][-1]
    if field == "integer_partial_vectors":
        case["calls"][0][field] += 1
    else:
        record = case if field in ("raw", "images") else case["calls"][0]
        key = "arrays" if field in ("raw", "images") else "decisions"
        path = tmp_path / record[key]
        with np.load(path, allow_pickle=False) as archive:
            contents = {key: archive[key].copy() for key in archive.files}
        contents[field].flat[0] = 0
        np.savez(path, **contents)
        record[key + "_sha256"] = digest(path)
    with pytest.raises(ValueError):
        compare(report, tmp_path)


def test_streamed_comparison_measures_output_and_downstream_policy_changes(tmp_path):
    import copy

    report = campaign(tmp_path)
    streamed = copy.deepcopy(report["cases"][-1])
    streamed["case"] += "-streamed-inverse"
    raw = np.full((1, 3, 2, 2), 1.01, np.float32)
    path = tmp_path / "changed-output.npz"
    np.savez(path, raw=raw, images=np.ones(raw.shape, np.uint8))
    streamed["arrays"], streamed["arrays_sha256"] = str(path), digest(path)
    decisions = tmp_path / "changed-policy.npz"
    np.savez(
        decisions,
        selected_sfc46=np.array([False, False]),
        estimated_f2=np.array([1, 2], np.float32),
        estimated_sfc46=np.array([2, 3], np.float32),
    )
    row = streamed["calls"][0]
    row["decisions"], row["decisions_sha256"] = decisions.name, digest(decisions)
    row["product_execution"]["selected_row_n128_windows"] += 2
    report["cases"].append(streamed)
    result = measure_streamed(report, tmp_path)[0]
    assert not result["raw_byte_identical"] and result["images_byte_identical"]
    assert result["raw_vs_materialized"]["maximum_absolute_error"] > 0
    assert result["policy_calls"][0]["changed_selection_regions"] == 1
    assert not result["policy_calls"][0]["policy_values_byte_identical"]
    # Existing shared storage remains a strict byte-identity control.
    assert compare(report, tmp_path)[0]["raw_byte_identical"]
