"""Generic reported product-counter consistency checks.

No operand replay or zero-mask legality proof is implied by these bounds.
"""

EXECUTION_FIELDS = (
    "product_invocations",
    "dense_plane_rows",
    "selected_plane_rows",
    "dense_row_n128_windows",
    "selected_row_n128_windows",
    "dense_weight_planes",
    "selected_weight_planes",
    "nonfinite_rhs_planes",
    "lhs_scalar_values_inspected",
    "rhs_scalar_values_inspected",
    "lhs_scalar_values_gathered",
    "output_scalar_values_scattered",
    "output_scalar_values_zero_initialized",
)


def audit_execution(counters, dense_vectors):
    """Sanity-check reported aggregate counters, without certifying row masks."""
    fields = EXECUTION_FIELDS
    if any(type(counters.get(key)) is not int or counters[key] < 0 for key in fields):
        raise ValueError("nonnegative integer execution counters required")
    if counters["dense_row_n128_windows"] != dense_vectors:
        raise ValueError("execution counter differs from independent dense geometry")
    for selected, dense in (
        ("selected_plane_rows", "dense_plane_rows"),
        ("selected_row_n128_windows", "dense_row_n128_windows"),
        ("selected_weight_planes", "dense_weight_planes"),
        ("nonfinite_rhs_planes", "selected_weight_planes"),
        ("product_invocations", "dense_weight_planes"),
        ("selected_weight_planes", "selected_plane_rows"),
        ("dense_weight_planes", "dense_plane_rows"),
        ("lhs_scalar_values_gathered", "lhs_scalar_values_inspected"),
    ):
        if counters[selected] > counters[dense]:
            raise ValueError("inconsistent selected/scanned execution counters")
    if (
        counters["lhs_scalar_values_inspected"] < counters["dense_plane_rows"]
        or counters["rhs_scalar_values_inspected"] < counters["dense_weight_planes"]
    ):
        raise ValueError("operand scan counters cannot cover reported geometry")
    return counters["selected_row_n128_windows"]


def audit_layer_totals(case):
    if not case["calls"] or not all(
        "product_execution" in row for row in case["calls"]
    ):
        raise ValueError("complete per-layer execution coverage required")
    for key in EXECUTION_FIELDS:
        if (
            sum(row["product_execution"][key] for row in case["calls"])
            != case["product_execution"][key]
        ):
            raise ValueError("per-layer execution counters differ from case aggregate")
