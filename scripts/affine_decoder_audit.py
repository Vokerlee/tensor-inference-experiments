"""Independent complete-array, source/state and affine work-ledger checks.

This auditor does not import the affine policy or convolution implementation.
It checks geometry, admissible work relationships and complete output bytes.
It cannot reconstruct every row-level path decision from aggregate counters.
"""

from math import ceil, isfinite
import re

import numpy as np

from backend_replay import BACKENDS, IDENTITY, settings
from encoded_history_replay import audit_source9_state
from packed_history_audit import audit_state, audit_work


COUNTERS = (
    "integer_partial_vectors",
    "direct_reuse_partial_vectors",
    "strong_union_partial_vectors",
    "affine_correction_vector_updates",
    "affine_weight_correction_vector_updates",
    "affine_saved_vectors_before_cost",
    "affine_setup_rejected_k_groups",
    "affine_selected_rows",
    "ordinary_four_selected_rows",
)


def audit_affine_counts(row, policy):
    """Audit integer and conversion counts against physical K/N geometry."""
    if row["temporal_algorithm"] != "affine" or row["K"] != 256 or row["N"] != 128:
        raise ValueError("physical affine A8 matrix contract required")
    for key in COUNTERS:
        value = row.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"nonnegative integer affine counter required: {key}")
    batch, channels, _, _, _ = row["input_shape"]
    _, outputs, time, height, width = row["output_shape"]
    groups = batch * height * width * ceil(9 * channels / 256)
    paired = groups * (time // 2) * ceil(outputs / 128)
    source_plan = groups * (time // 2)
    fast = row["fast_rows_k_n_groups"]
    selected = row["affine_selected_rows"] + row["ordinary_four_selected_rows"]
    issued = row["integer_partial_vectors"]
    strong = row["strong_union_partial_vectors"]
    direct = row["direct_reuse_partial_vectors"]
    forced = policy["force_direct"]
    if (
        row["source_plan_row_k_groups"] != source_plan
        or not 0 <= selected <= fast <= paired
        or not 0 <= strong <= direct <= 3 * time * groups * ceil(outputs / 128)
        or (not forced and issued > strong)
        or (forced and (issued != direct or selected or fast))
        or row["affine_correction_vector_updates"] > 4 * selected
        or row["affine_weight_correction_vector_updates"] > 4 * selected
        or row["affine_saved_vectors_before_cost"] > 6 * paired
        or (not forced and strong - issued > row["affine_saved_vectors_before_cost"])
    ):
        raise ValueError("affine physical work/selection relationship changed")
    net = row["affine_net_saved_vector_equivalents"]
    if not isinstance(net, (int, float)) or not isfinite(net) or net < 0:
        raise ValueError("finite nonnegative abstract net saving required")
    if not forced and net > strong - issued + 1e-7:
        raise ValueError("net saving exceeds issued-vector saving")
    for key in ("affine_setup_budget_vectors", "affine_vector_update_cost"):
        if row[key] != policy[key]:
            raise ValueError("affine cost hint differs from policy")
    conversions = {
        key: row.get(key, 0)
        for key in (
            "integer_epilogue_rows",
            "integer_core_conversion_values",
            "integer_output_conversion_values",
        )
    }
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0
        for value in conversions.values()
    ):
        raise ValueError("nonnegative integer conversion counters required")
    if policy["affine_epilogue"] == "int32":
        core = conversions["integer_core_conversion_values"]
        if (
            conversions["integer_epilogue_rows"] != selected
            or not 4 * selected <= core <= 4 * selected * min(128, outputs)
            or 2 * conversions["integer_output_conversion_values"] != core
        ):
            raise ValueError("integer epilogue conversion count differs")
    elif any(conversions.values()):
        raise ValueError("FP32 epilogue must not claim integer conversions")


def owned_state(report, case, capture, layers):
    policy = settings(report)
    if policy["cache_plain_int8"] or policy["cache_bits"] != 8:
        rows = audit_state(
            case,
            layers,
            policy["cache_bits"],
            packed_receiver=policy["packed_cache_receiver"],
        )
    else:
        rows = audit_source9_state(case, layers)
    audit_work(report, case, capture, layers)
    return rows


def compare(
    current,
    reference,
    current_arrays,
    reference_arrays,
    layers,
    capture,
    *,
    allow_engine_change=False,
):
    for report in (current, reference):
        if (
            report.get("status") != "complete"
            or report.get("kind")
            not in ("wan-affine-encoded-history-decoder", "wan-encoded-history-decoder")
            or report.get("engine", {}).get("dirty", True)
            or any(settings(report)[key] != "engine" for key in BACKENDS)
            or not re.fullmatch(
                "[0-9a-f]{64}", report.get("product_library_sha256", "")
            )
        ):
            raise ValueError("complete native encoded-history affine controls required")
    fields = tuple(key for key in IDENTITY if key != "kind")
    if any(current.get(key) != reference.get(key) for key in fields):
        raise ValueError("affine workload identity differs")
    engine_changed = any(
        current.get(key) != reference.get(key)
        for key in ("engine", "product_library_sha256")
    )
    if engine_changed and not allow_engine_change:
        raise ValueError(
            "engine/library change requires an explicit combined-comparison declaration"
        )
    actual, expected = settings(current), settings(reference)
    allowed = {
        "temporal_algorithm",
        "affine_setup_budget_vectors",
        "affine_vector_update_cost",
        "affine_epilogue",
        "force_direct",
    }
    if (
        actual["temporal_algorithm"] != "affine"
        or expected["temporal_algorithm"] not in ("two-tap", "affine")
        or (expected["temporal_algorithm"] == "affine" and not expected["force_direct"])
        or actual["source_history"] != "encoded-frames"
        or {key: value for key, value in actual.items() if key not in allowed}
        != {key: value for key, value in expected.items() if key not in allowed}
    ):
        raise ValueError("only declared affine execution choices may change")
    controls = {case["case"]: case for case in reference["cases"]}
    if len(controls) != len(reference["cases"]) or not controls:
        raise ValueError("nonempty unique reference cases required")
    results, seen = [], set()
    for case in current["cases"]:
        name = case["case"]
        if name in seen or name not in controls or case.get("status") != "complete":
            raise ValueError("complete unique matched affine case required")
        seen.add(name)
        control = controls[name]
        if control.get("status") != "complete":
            raise ValueError("complete affine reference case required")
        state = owned_state(current, case, capture, layers)
        reference_state = owned_state(reference, control, capture, layers)
        if state != reference_state or len(case["calls"]) != len(control["calls"]):
            raise ValueError("affine execution changed owned state geometry")
        for left, right in zip(case["calls"], control["calls"]):
            audit_affine_counts(left, actual)
            if expected["temporal_algorithm"] == "affine":
                audit_affine_counts(right, expected)
            if (
                left["direct_reuse_partial_vectors"]
                != right["direct_reuse_partial_vectors"]
            ):
                raise ValueError("matched source direct-reuse work differs")
        for key in ("raw", "images"):
            left, right = current_arrays[name][key], reference_arrays[name][key]
            if (
                left.shape != right.shape
                or left.dtype != right.dtype
                or left.tobytes() != right.tobytes()
            ):
                raise ValueError("complete affine output bytes differ")
        results.append(
            {
                "case": name,
                "bit_identical": True,
                "engine_changed": engine_changed,
                "call_ledgers": len(case["calls"]),
                "owned_state": state,
                "counters": {
                    key: sum(row.get(key, 0) for row in case["calls"])
                    for key in COUNTERS
                    + (
                        "integer_epilogue_rows",
                        "integer_core_conversion_values",
                        "integer_output_conversion_values",
                    )
                },
            }
        )
    if seen != set(controls):
        raise ValueError("incomplete affine comparison coverage")
    return results
