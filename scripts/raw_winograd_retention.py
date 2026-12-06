"""Conditional rectangular N-outer schedules for the verified raw column cache.

Logical reservations and byte/context counts only. Assume compact BF16 channel
storage, stride-one 3x3 convolution with unit padding, and caller-supplied raw
source. Bank packing, DMA overlap and general-memory graph lifetime are not
proved. The conservative twelve-plane witness and verified six-plane online
collector are separate controls; the latter also reserves one retired vector.
"""

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Shape:
    height: int
    width: int
    channels: int
    outputs: int

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in vars(self).values()):
            raise ValueError("positive integer H,W,C,O required")


def axis_parts(pixels, tile):
    windows = ceil(pixels / 2)
    if not 1 <= tile <= windows:
        raise ValueError("tile must fit the F2 window axis")
    return [
        dict(
            windows=min(tile, windows - start),
            source_pixels=min(2 * min(start + tile, windows) + 1, pixels)
            - max(2 * start - 1, 0),
        )
        for start in range(0, windows, tile)
    ]


def arena(sizes):
    offset, result = 0, {}
    for name, size in sizes.items():
        offset = (offset + 63) // 64 * 64
        result[name] = dict(offset=offset, bytes=size)
        offset += size
    return result, (offset + 63) // 64 * 64


RESULT_MODELS = ("conservative12", "online6")


def result_bytes(windows, result_model):
    if result_model not in RESULT_MODELS:
        raise ValueError("a supported result model is required")
    return (
        (12 if result_model == "conservative12" else 6) * windows * 128 * 4
        + 4096
        + (512 if result_model == "online6" else 0)
    )


def reservation(
    shape,
    windows,
    source_pixels,
    *,
    im2col_argument_bytes=0,
    result_model="conservative12",
):
    if windows < 1 or source_pixels < 1 or im2col_argument_bytes < 0:
        raise ValueError(
            "positive cohort and nonnegative line-buffer reservation required"
        )
    k = min(shape.channels, 256)
    arguments, argument_bytes = arena(
        dict(
            raw_bf16_source=2 * source_pixels * shape.channels,
            final_column_codes=4 * windows * k,
            final_column_steps=16 * windows,
            window_transform_scratch=16 * k,
            current_weight_bank=32768,
            current_weight_steps=512,
            scalar_control_reserve=4096,
            im2col_argument_reserve=im2col_argument_bytes,
        )
    )
    if result_model not in RESULT_MODELS:
        raise ValueError("a supported result model is required")
    result_sizes = (
        dict(
            current_column=4 * windows * 128 * 4,
            retirement=2 * windows * 128 * 4,
            spatial=4 * windows * 128 * 4,
            vertical_scratch=2 * windows * 128 * 4,
            result_control_reserve=4096,
        )
        if result_model == "conservative12"
        else dict(
            spatial=4 * windows * 128 * 4,
            vertical_scratch=2 * windows * 128 * 4,
            retired_vector=512,
            result_control_reserve=4096,
        )
    )
    results, reserved_result_bytes = arena(result_sizes)
    assert reserved_result_bytes == result_bytes(windows, result_model)
    return dict(
        arguments=arguments,
        results=results,
        argument_reserved_bytes=argument_bytes,
        result_reserved_bytes=reserved_result_bytes,
    )


def frontier(
    shape,
    *,
    argument_budget=2 * 1024**2,
    result_budget=2 * 1024**2,
    im2col_argument_bytes=0,
    result_model="conservative12",
):
    if min(argument_budget, result_budget) < 1 or im2col_argument_bytes < 0:
        raise ValueError("positive budgets and nonnegative im2col reservation required")
    if result_model not in RESULT_MODELS:
        raise ValueError("a supported result model is required")
    axes = []
    for pixels in (shape.height, shape.width):
        rows = []
        for tile in range(1, ceil(pixels / 2) + 1):
            parts = axis_parts(pixels, tile)
            rows.append(
                dict(
                    tile=tile,
                    cohorts=len(parts),
                    max_source=max(p["source_pixels"] for p in parts),
                    total_source=sum(p["source_pixels"] for p in parts),
                )
            )
        axes.append(rows)
    candidates = []
    groups, panels = ceil(shape.channels / 256), ceil(shape.outputs / 128)
    all_windows = ceil(shape.height / 2) * ceil(shape.width / 2)
    for y in axes[0]:
        for x in axes[1]:
            windows = y["tile"] * x["tile"]
            # Cheap result bound avoids constructing impossible large arenas.
            if result_bytes(windows, result_model) > result_budget:
                continue
            live = reservation(
                shape,
                windows,
                y["max_source"] * x["max_source"],
                im2col_argument_bytes=im2col_argument_bytes,
                result_model=result_model,
            )
            if live["argument_reserved_bytes"] > argument_budget:
                continue
            cohorts = y["cohorts"] * x["cohorts"]
            candidates.append(
                dict(
                    tile_windows=[y["tile"], x["tile"]],
                    cohorts=cohorts,
                    logical_general_source_bytes=2
                    * y["total_source"]
                    * x["total_source"]
                    * shape.channels,
                    weight_contexts=cohorts * groups * panels * 16,
                    logical_padded_weight_context_bytes=cohorts
                    * groups
                    * panels
                    * 16
                    * (32768 + 512),
                    transform_scalar_additions=32
                    * all_windows
                    * shape.channels
                    * panels,
                    encoded_values=16 * all_windows * shape.channels * panels,
                    dense_input_vectors=16 * all_windows * groups * panels,
                    **live,
                )
            )
    candidates.sort(
        key=lambda c: (
            c["weight_contexts"],
            c["logical_general_source_bytes"],
            c["argument_reserved_bytes"],
            c["tile_windows"],
        )
    )
    retained, best_source = [], float("inf")
    for row in candidates:
        if row["logical_general_source_bytes"] < best_source:
            retained.append(row)
            best_source = row["logical_general_source_bytes"]
    return dict(
        feasible_candidates=len(candidates),
        frontier=retained,
        shape=vars(shape),
        argument_budget=argument_budget,
        result_budget=result_budget,
        im2col_argument_bytes=im2col_argument_bytes,
        result_model=result_model,
        full_general_source_bytes=2 * shape.height * shape.width * shape.channels,
        full_fp32_output_bytes=4 * shape.height * shape.width * shape.outputs,
        prepared_padded_weight_bytes=16 * groups * panels * (32768 + 512),
    )
