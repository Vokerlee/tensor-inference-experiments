"""Count producer cells and window metadata requests, without a bank model.

Supports dense stride-one 3x3 convolution. A cell maximum can be reused as an
exact window bound only when all its valid source positions are included.
Padding values outside the source are zero and need no stored scale record.
"""

from math import ceil


def axis(length: int, tile: int, grid: int, padding: int, origin: int) -> dict:
    if (length < 1 or tile not in (2, 4) or grid not in (2, 4, 8)
            or padding not in (0, 1) or length + 2 * padding - 2 < 1):
        raise ValueError("nonempty supported 3x3 convolution axis required")
    output = length + 2 * padding - 2
    cells = (length - 1 - origin) // grid - (0 - origin) // grid + 1
    requests = complete = windows = 0
    histogram = {}
    for start in range(-padding, output - padding, tile):
        low, high = max(0, start), min(length, start + tile + 2)
        touched = list(range((low - origin) // grid, (high - 1 - origin) // grid + 1))
        requests += len(touched)
        windows += 1
        histogram[str(len(touched))] = histogram.get(str(len(touched)), 0) + 1
        for cell in touched:
            cell_low = max(0, origin + cell * grid)
            cell_high = min(length, origin + (cell + 1) * grid)
            complete += int(low <= cell_low and cell_high <= high)
    return {"source_cells": cells, "windows": windows, "cell_requests": requests,
            "complete_cell_requests": complete, "request_histogram": histogram}


def geometry(channels: int, height: int, width: int, *, tile: int = 2,
             grid: int = 2, group: int = 32, padding: int = 1,
             origin: int = 0, producer_lanes: int = 128) -> dict:
    if channels < 1 or group not in (32, 128, 256) or producer_lanes != 128:
        raise ValueError("positive channels, supported group and N128 producer required")
    vertical = axis(height, tile, grid, padding, origin)
    horizontal = axis(width, tile, grid, padding, origin)
    channel_groups = ceil(channels / group)
    stored = vertical["source_cells"] * horizontal["source_cells"] * channel_groups
    requests = vertical["cell_requests"] * horizontal["cell_requests"] * channel_groups
    complete = vertical["complete_cell_requests"] * horizontal["complete_cell_requests"] * channel_groups
    # Full-stripe retention is one explicit implementation, not a lower bound.
    # Cell-major is a conditional order for one N128 producer output window.
    padded_width = horizontal["source_cells"] * grid
    padded_channels = channel_groups * group
    return {"channels": channels, "height": height, "width": width,
            "tile": tile, "grid": grid, "group": group, "padding": padding,
            "origin": origin, "windows": vertical["windows"] * horizontal["windows"],
            "stored_scale_records": stored, "scale_bytes_int16": 2 * stored,
            "uncached_scale_record_requests": requests,
            "requests_covering_entire_valid_cell": complete,
            "requests_covering_partial_cell": requests - complete,
            "source_values": channels * height * width,
            "padded_cell_values": stored * group * grid**2,
            "raster_full_stripe_bf16_bytes_assumed": grid * padded_width * padded_channels * 2,
            "cell_major_one_n_window_bf16_bytes_assumed": grid**2 * producer_lanes * 2,
            "cell_major_one_n_window_fp32_bytes_assumed": grid**2 * producer_lanes * 4,
            "vertical": vertical, "horizontal": horizontal}
