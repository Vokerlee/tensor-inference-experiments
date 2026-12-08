"""Matched column lifetimes and explicit context-order permutation.

Keep the conservative36-plane version-tag reservation. Arrays shrink, but all
36 planes are initialized/updated over time. Spatial arithmetic still performs
56RN FP32 RMWs and16RN first writes; port location/energy remains unspecified.
"""

from audit_coherent46_headers import ORBITS
from typed_convolution_storage import ServiceStorage, footprint as global_footprint


def footprint(
    layout,
    channels,
    outputs,
    regions,
    slots,
    contract,
    service=ServiceStorage(),
    *,
    rowwise=False,
):
    if layout.input_geometry != "complex46" or type(rowwise) is not bool:
        raise ValueError("implemented ordered complex columns required")
    result = global_footprint(
        layout, channels, outputs, regions, slots, contract, service
    )
    n = min(outputs, 128)
    width = 4 if layout.format == "fp32" else 2
    result["result"].update(
        coordinate_owned_bytes=(12 * width + 4 + (4 if layout.format == "bf16" else 0))
        * regions
        * n,
        inverse_workspace_bytes=(64 * regions + 32) * n
        if rowwise
        else 96 * regions * n,
    )
    result["result_peak_bytes"] = sum(result["result"].values())
    return result


def maximum_cohort(
    layout,
    channels,
    outputs,
    regions,
    slots,
    contract,
    service=ServiceStorage(),
    *,
    rowwise=False,
):
    if type(regions) is not int or regions < 1:
        raise ValueError("positive complete region coverage required")
    low, high = 0, regions
    while low < high:
        middle = (low + high + 1) // 2
        use = footprint(
            layout, channels, outputs, middle, slots, contract, service, rowwise=rowwise
        )
        if (
            use["argument_peak_bytes"] <= contract.argument_bytes
            and use["result_peak_bytes"] <= contract.result_bytes
        ):
            low = middle
        else:
            high = middle - 1
    return low


def execution_keys(contexts):
    # Independent canonical conjugacy enumeration; Context.group remains Kstart.
    columns = tuple(
        3 if j in (3, 4) else j for _, j, pieces in ORBITS for _ in range(pieces)
    )
    return tuple(
        (context.panel, context.group, context.order)
        for context in sorted(
            contexts,
            key=lambda item: (
                item.panel,
                columns[item.order],
                item.group,
                item.order,
            ),
        )
    )


def spatial_accesses(regions, outputs):
    if any(type(value) is not int or value < 1 for value in (regions, outputs)):
        raise ValueError("positive spatial coverage required")
    # Logical tensor-edge accesses, NOT measured SRAM transactions. A full
    # vertical-retention implementation may place these edges differently.
    return dict(
        spatial_partial_read_bytes=56 * regions * outputs * 4,
        spatial_partial_write_bytes=72 * regions * outputs * 4,
        spatial_final_read_bytes=16 * regions * outputs * 4,
    )
