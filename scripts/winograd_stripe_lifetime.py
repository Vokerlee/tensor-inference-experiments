"""Versioned buffer witnesses for known retained-source and K-stripe schedules.

Operations are serialized semantic events, not clocks. Buffers have disjoint
64-byte-aligned addresses in two declared arenas. This verifies reservation
and dependencies, not bank ports, DMA gathers, overlap, area or energy.
Encoded source and transformed weight banks are already in general memory.
"""

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Geometry:
    region_rows: int
    region_columns: int
    channels: int
    outputs: int
    transform_bytes: int = 2
    schedule: str = "stripe-scatter"
    argument_budget: int = 2 * 1024**2
    result_budget: int = 2 * 1024**2
    argument_scratch: int = 4096
    result_scratch: int = 4096

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x < 1
                for x in (
                    self.region_rows,
                    self.region_columns,
                    self.channels,
                    self.outputs,
                    self.argument_budget,
                    self.result_budget,
                )
            )
            or self.transform_bytes not in (2, 4)
            or self.schedule not in ("retained-late", "stripe-late", "stripe-scatter")
            or min(self.argument_scratch, self.result_scratch) < 0
        ):
            raise ValueError(
                "positive geometry/budgets and a supported declared schedule required"
            )


def arena(sizes):
    cursor, slots = 0, {}
    for name, size in sizes.items():
        cursor = (cursor + 63) // 64 * 64
        slots[name] = dict(offset=cursor, bytes=size)
        cursor += size
    return slots, (cursor + 63) // 64 * 64


def witness(geometry):
    g = geometry
    windows = 4 * g.region_rows * g.region_columns
    pixels = (4 * g.region_rows + 2) * (4 * g.region_columns + 2)
    groups, panels = ceil(g.channels / 256), ceil(g.outputs / 128)
    retained = g.schedule == "retained-late"
    scatter = g.schedule == "stripe-scatter"
    source_channels = (
        ceil((g.channels if retained else min(g.channels, 256)) / 128) * 128
    )
    source_bytes = pixels * source_channels
    metadata_bytes = pixels * (source_channels // 128) * 2
    vector_plane = windows * 128 * 4
    argument, arg_bytes = arena(
        dict(
            source=source_bytes,
            headers=metadata_bytes,
            ranges=windows * (groups if retained else 1) * 2,
            normalization_exponents=windows * 2,
            first_stage=4 * windows * 256 * g.transform_bytes,
            coordinate=windows * 256 * g.transform_bytes,
            weights=256 * 128,
            weight_steps=128 * 4,
            codec_rows=2 * 2 * 256,
            argument_scratch=g.argument_scratch,
        )
    )
    result_sizes = dict(
        current_column=4 * vector_plane, digit_retirement=2 * vector_plane
    )
    if scatter:
        result_sizes.update(spatial=4 * vector_plane, vertical_scratch=2 * vector_plane)
    else:
        result_sizes.update(vertical=8 * vector_plane)
    result_sizes["result_scratch"] = g.result_scratch
    result, res_bytes = arena(result_sizes)
    record = dict(
        feasible=arg_bytes <= g.argument_budget and res_bytes <= g.result_budget,
        argument=argument,
        result=result,
        argument_reserved_bytes=arg_bytes,
        result_reserved_bytes=res_bytes,
        windows=windows,
        source_pixels=pixels,
        groups=groups,
        panels=panels,
        trace=[],
        counters={},
    )
    if not record["feasible"]:
        return record
    versions = {"general_source": 0, "general_weights": 0}
    trace, counters = record["trace"], record["counters"]

    def emit(kind, tag, reads=(), writes=(), **actions):
        inputs = [[name, versions[name]] for name in reads]
        produced = []
        for name in writes:
            versions[name] = versions.get(name, 0) + 1
            produced.append([name, versions[name]])
        trace.append(
            dict(
                kind=kind, tag=list(tag), reads=inputs, writes=produced, actions=actions
            )
        )
        for name, count in actions.items():
            counters[name] = counters.get(name, 0) + count

    def load_source(panel, group, column):
        live = g.channels if retained else min(256, g.channels - group * 256)
        padded = ceil(live / 128) * 128
        emit(
            "load-source",
            (panel, group, column),
            ("general_source",),
            ("source", "headers"),
            logical_general_source_bytes=pixels * (padded + padded // 128 * 2),
            source_load_events=1,
        )
        emit(
            "range-ready",
            (panel, group, column),
            ("source", "headers"),
            ("ranges",),
            common_window_range_groups=windows * (groups if retained else 1),
        )

    if retained:
        load_source(-1, -1, -1)
    for panel in range(panels):
        if scatter:
            order = [(k, j) for k in range(groups) for j in range(4)]
        else:
            order = [(k, j) for j in range(4) for k in range(groups)]
        for group, column in order:
            if not retained and (not scatter or column == 0):
                load_source(panel, group, column)
            live = min(256, g.channels - group * 256)
            tag = (panel, group, column)
            emit(
                "first-stage",
                tag,
                ("source", "ranges"),
                ("first_stage",),
                input_transform_scalar_additions=4 * windows * live,
                source_transform_value_reads=8 * windows * live,
            )
            for row in range(4):
                coordinate = (*tag, row)
                emit(
                    "load-weights",
                    coordinate,
                    ("general_weights",),
                    ("weights", "weight_steps"),
                    logical_general_weight_bytes=256 * 128 + 128 * 4,
                    weight_contexts=1,
                )
                emit(
                    "coordinate-ready",
                    coordinate,
                    ("first_stage", "ranges"),
                    ("coordinate", "normalization_exponents", "codec_rows"),
                    input_transform_scalar_additions=windows * live,
                )
                emit(
                    "coordinate-product",
                    coordinate,
                    (
                        "coordinate",
                        "normalization_exponents",
                        "codec_rows",
                        "weights",
                        "weight_steps",
                    ),
                    ("digit_retirement",),
                    post_digit_coordinate_vectors=windows,
                )
                reads = ["digit_retirement"]
                if row or (not scatter and group):
                    reads.append("current_column")
                emit(
                    "receive",
                    coordinate,
                    reads,
                    ("current_column",),
                    fp32_inverse_accum_vector_additions=(
                        windows if not scatter and group else 0
                    ),
                )
            if scatter:
                emit(
                    "inverse-vertical",
                    tag,
                    ("current_column",),
                    ("vertical_scratch",),
                    fp32_inverse_accum_vector_additions=4 * windows,
                )
                horizontal = (2, 4, 4, 2)[column] - (
                    2 if group == 0 and column in (0, 1) else 0
                )
                reads = (
                    ("vertical_scratch",)
                    if group == column == 0
                    else ("vertical_scratch", "spatial")
                )
                emit(
                    "scatter",
                    tag,
                    reads,
                    ("spatial",),
                    fp32_inverse_accum_vector_additions=horizontal * windows,
                )
            elif group == groups - 1:
                reads = (
                    ("current_column",)
                    if column == 0
                    else ("current_column", "vertical")
                )
                emit(
                    "inverse-column",
                    tag,
                    reads,
                    ("vertical",),
                    fp32_inverse_accum_vector_additions=4 * windows,
                )
        emit(
            "output",
            (panel,),
            ("spatial" if scatter else "vertical",),
            (),
            fp32_inverse_accum_vector_additions=0 if scatter else 8 * windows,
            final_physical_scalar_lanes=4 * windows * 128,
            final_valid_scalar_values=4 * windows * min(128, g.outputs - panel * 128),
        )
    return record
