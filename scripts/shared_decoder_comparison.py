"""Byte-level paired controls for a shared-bank decoder campaign.

This compares actual outputs and saved live policy values. It does not
regenerate the observer or infer chip traffic from reference execution.
"""

from pathlib import Path

import numpy as np

from activation_pilot import digest
from sana_decoder_feedback import metrics


def _arrays(path, expected):
    if digest(path) != expected:
        raise ValueError("shared-control evidence container changed")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def compare(report, directory):
    directory = Path(directory)
    cases = {case["case"]: case for case in report["cases"]}
    checked = []
    for label, shared in cases.items():
        if not label.endswith("-shared-bank"):
            continue
        baseline = cases[label.removesuffix("-shared-bank")]
        if baseline["status"] != "complete" or shared["status"] != "complete":
            raise ValueError("complete paired shared-bank controls required")
        a = _arrays(Path(baseline["arrays"]), baseline["arrays_sha256"])
        b = _arrays(Path(shared["arrays"]), shared["arrays_sha256"])
        for key in ("raw", "images"):
            if (
                a[key].shape != b[key].shape
                or a[key].dtype != b[key].dtype
                or a[key].tobytes() != b[key].tobytes()
            ):
                raise ValueError(
                    "shared-bank output differs from original receiving path"
                )
        if len(baseline["calls"]) != len(shared["calls"]):
            raise ValueError("shared-bank call trace length differs")
        decisions = 0
        for before, after in zip(baseline["calls"], shared["calls"]):
            for key in ("layer", "input_index", "input_shape", "output_shape"):
                if before[key] != after[key]:
                    raise ValueError("shared-bank call geometry differs")
            if "decisions" not in before:
                continue
            old = _arrays(directory / before["decisions"], before["decisions_sha256"])
            new = _arrays(directory / after["decisions"], after["decisions_sha256"])
            for key in ("selected_sfc46", "estimated_f2", "estimated_sfc46"):
                if (
                    old[key].shape != new[key].shape
                    or old[key].dtype != new[key].dtype
                    or old[key].tobytes() != new[key].tobytes()
                ):
                    raise ValueError("shared-bank live policy differs")
            for key in ("integer_partial_vectors", "observer"):
                if before[key] != after[key]:
                    raise ValueError("shared-bank work or observer differs")
            if (
                before["product_execution"]["selected_row_n128_windows"]
                != after["product_execution"]["selected_row_n128_windows"]
            ):
                raise ValueError("shared-bank executed row windows differ")
            decisions += 1
        checked.append(
            {
                "case": label,
                "baseline": baseline["case"],
                "raw_byte_identical": True,
                "image_byte_identical": True,
                "policy_calls_byte_identical": decisions,
            }
        )
    return checked


def measure_streamed(report, directory):
    """Measure changed inverse rounding, allowing its downstream policy effects."""
    directory = Path(directory)
    cases = {case["case"]: case for case in report["cases"]}
    checked = []
    for label, streamed in cases.items():
        if not label.endswith("-shared-bank-streamed-inverse"):
            continue
        baseline = cases[label.removesuffix("-streamed-inverse")]
        if baseline["status"] != "complete" or streamed["status"] != "complete":
            raise ValueError("complete streamed/materialized controls required")
        original = _arrays(Path(baseline["arrays"]), baseline["arrays_sha256"])
        current = _arrays(Path(streamed["arrays"]), streamed["arrays_sha256"])
        if len(baseline["calls"]) != len(streamed["calls"]):
            raise ValueError("streamed call coverage differs")
        changes = []
        for index, (before, after) in enumerate(
            zip(baseline["calls"], streamed["calls"])
        ):
            for key in ("layer", "input_index", "input_shape", "output_shape"):
                if before[key] != after[key]:
                    raise ValueError("streamed graph geometry differs")
            if "decisions" not in before:
                continue
            a = _arrays(directory / before["decisions"], before["decisions_sha256"])
            b = _arrays(directory / after["decisions"], after["decisions_sha256"])
            fields = ("selected_sfc46", "estimated_f2", "estimated_sfc46")
            if any(
                a[key].shape != b[key].shape or a[key].dtype != b[key].dtype
                for key in fields
            ):
                raise ValueError("streamed policy array geometry differs")
            changes.append(
                {
                    "call": index,
                    "layer": after["layer"],
                    "input_index": after["input_index"],
                    "changed_selection_regions": int(
                        np.count_nonzero(a["selected_sfc46"] != b["selected_sfc46"])
                    ),
                    "policy_values_byte_identical": all(
                        a[key].tobytes() == b[key].tobytes() for key in fields
                    ),
                    "original_issued_windows": before["product_execution"][
                        "selected_row_n128_windows"
                    ],
                    "streamed_issued_windows": after["product_execution"][
                        "selected_row_n128_windows"
                    ],
                }
            )
        checked.append(
            {
                "case": label,
                "baseline": baseline["case"],
                **{
                    key + "_byte_identical": current[key].shape == original[key].shape
                    and current[key].dtype == original[key].dtype
                    and current[key].tobytes() == original[key].tobytes()
                    for key in ("raw", "images")
                },
                "raw_vs_materialized": metrics(current["raw"], original["raw"]),
                "image_vs_materialized": metrics(
                    current["images"], original["images"]
                ),
                "policy_calls": changes,
                "scope": "Inverse summation changed; later current inputs, decisions and work may change; no task-quality or energy conclusion",
            }
        )
    return checked
