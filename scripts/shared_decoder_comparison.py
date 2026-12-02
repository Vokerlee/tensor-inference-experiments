"""Byte-level paired controls for a shared-bank decoder campaign.

This compares actual outputs and saved live policy values. It does not
regenerate the observer or infer chip traffic from reference execution.
"""

from pathlib import Path

import numpy as np

from activation_pilot import digest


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
