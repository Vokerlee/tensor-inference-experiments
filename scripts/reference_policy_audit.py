"""Independent NumPy checks binding an offline control to saved live choices."""

import numpy as np

from paired_observer_policy_audit import match_fields


SCOPE = "offline reference choices; current source encodings and observers remain live"


def audit_reference_call(row, arrays, before, original, index):
    for key in ("layer", "input_index", "input_shape", "output_shape"):
        if row[key] != before[key]:
            raise ValueError("offline reference call geometry differs")
    mask = original["selected_sfc46"]
    current, live = arrays["selected_sfc46"], arrays["live_selected_sfc46"]
    if (
        mask.dtype != np.bool_
        or mask.shape != current.shape
        or current.dtype != np.bool_
        or not np.array_equal(mask, current)
        or live.dtype != np.bool_
        or live.shape != mask.shape
    ):
        raise ValueError("offline reference choices differ from bound reference")
    match_fields(
        row["reference_policy"],
        {
            "mode": "offline-reference",
            "reference_call": index,
            "reference_decisions": before["decisions"],
            "reference_decisions_sha256": before["decisions_sha256"],
            "regions_different_from_live_rule": int(np.count_nonzero(mask != live)),
            "scope": SCOPE,
        },
        "offline reference metadata differs",
    )
    return mask


def audit_reference_case(case, baseline):
    match_fields(
        case["reference_policy"],
        {
            "mode": "offline-reference",
            "reference_case": baseline["case"],
            "replayed_calls": sum("decisions" in row for row in baseline["calls"]),
            "scope": SCOPE,
        },
        "offline reference case coverage differs",
    )
