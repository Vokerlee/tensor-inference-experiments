"""Independent joint inventory/admission; no runtime planner import."""

from audit_typed_convolution_storage import inventory


def footprint(settings, channels, outputs, regions):
    engines = settings["row_engines"]
    if type(engines) is not int or not 1 <= engines <= 128:
        raise ValueError("bounded row-engine count required")
    layout = settings.get("inverse_layout", "ordered-column-rows")
    if layout not in ("packed-column", "ordered-column", "ordered-column-rows"):
        raise ValueError("a declared materialized or row-wise layout required")
    use = inventory(
        dict(input_geometry="complex46", format=settings["format"]),
        channels,
        outputs,
        regions,
        settings["rhs_slots"],
        settings["memory"],
        settings["service"],
        ordered_columns=layout != "packed-column",
        rowwise_columns=layout == "ordered-column-rows",
    )
    result = use["result"]
    n = min(outputs, 128)
    materialized = {
        "packed-column": 160 * regions,
        "ordered-column": 96 * regions,
        "ordered-column-rows": 64 * regions,
    }[layout]
    result["inverse_workspace_bytes"] = materialized * n + 8 * 128 * 4 * engines
    result["inverse_input_register_capacity_bytes"] = 128 * 4 * engines
    result["inverse_engine_control_reservation_bytes"] = 64 * engines
    use["result_peak_bytes"] = sum(result.values())
    return use


def check(plan):
    if plan.get("version") != 1 or plan.get("policy") != "joint-rowwise-column":
        raise ValueError("a declared joint storage plan required")
    settings, geometry = plan["settings"], plan["geometry"]
    memory, service = settings["memory"], settings["service"]
    if (
        type(settings["rhs_slots"]) is not int
        or not 1 <= settings["rhs_slots"] <= 4096
        or settings["format"] not in ("fp32", "fp16", "bf16")
        or any(
            type(memory[key]) is not int or memory[key] < 1
            for key in ("argument_bytes", "result_bytes", "queue_vectors")
        )
        or type(memory["padded_source"]) is not bool
        or any(type(value) is not int or value < 1 for value in service.values())
    ):
        raise ValueError(
            "positive independent queue, cache and service reservations required"
        )
    c, n, total = (geometry[key] for key in ("channels", "outputs", "regions"))
    if any(type(value) is not int or value < 1 for value in (c, n, total)):
        raise ValueError("positive current operator geometry required")
    limit = settings["region_limit"]
    r = plan["regions_per_batch"]
    if (
        type(limit) is not int
        or not 1 <= limit <= 128
        or type(r) is not int
        or not 1 <= r <= min(total, limit)
    ):
        raise ValueError("bounded complete cohort required")
    actual = footprint(settings, c, n, r)
    memory = settings["memory"]
    if (
        actual != plan["inventory"]
        or actual["argument_peak_bytes"] > memory["argument_bytes"]
        or actual["result_peak_bytes"] > memory["result_bytes"]
    ):
        raise ValueError("joint register/queue inventory or admission changed")
    following = None if r == min(total, limit) else footprint(settings, c, n, r + 1)
    if following != plan["next_inventory"]:
        raise ValueError("next cohort inventory changed")
    if (
        following is not None
        and following["argument_peak_bytes"] <= memory["argument_bytes"]
        and following["result_peak_bytes"] <= memory["result_bytes"]
    ):
        raise ValueError("cohort is not maximal")
    reason = (
        "complete-coverage"
        if r == total
        else "software-region-limit"
        if r == limit
        else "memory-budget"
    )
    if plan["limit"] != reason:
        raise ValueError("cohort limiting constraint changed")
    return actual
