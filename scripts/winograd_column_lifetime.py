"""Conservative finite storage for a column-streamed F2 inverse schedule.

One spatial cohort remains resident through all N128 panels. Within a panel,
loop transform column, K256 group, transform row: first-stage source values
are reused by all four rows, while every coordinate preserves ordered K sums.
Only one column of matrix products is retained. The trace accounts for declared
storage, not SRAM ports, latency, energy or an optimal loop nest. Source codes
are already prepared; producer quantization/fanout costs are outside this model.
"""

from dataclasses import dataclass
from math import ceil

import numpy as np
import torch


@dataclass(frozen=True)
class Geometry:
    region_rows: int
    region_columns: int
    channels: int
    outputs: int
    source_word_bytes: int = 1
    transform_word_bytes: int = 2
    source_group: int = 128
    transform_rows: int = 0
    stage_policy: str = "reuse"
    argument_scratch_bytes: int = 0
    result_scratch_bytes: int = 0

    def __post_init__(self):
        if any(
            type(x) is not int or x < 1
            for x in (
                self.region_rows,
                self.region_columns,
                self.channels,
                self.outputs,
            )
        ):
            raise ValueError(
                "positive integer cohort/channel/output dimensions required"
            )
        if (
            self.source_word_bytes not in (1, 2)
            or self.transform_word_bytes not in (2, 4)
            or self.source_group != 128
            or type(self.transform_rows) is not int
            or self.transform_rows < 0
            or self.stage_policy not in ("reuse", "recompute")
            or self.argument_scratch_bytes < 0
            or self.result_scratch_bytes < 0
        ):
            raise ValueError(
                "supported source/transform words and nonnegative scratch required"
            )


def footprint(geometry):
    g = geometry
    regions = g.region_rows * g.region_columns
    windows = 4 * regions
    source_channels = ceil(g.channels / 128) * 128
    k_groups = ceil(g.channels / 256)
    input_pixels = (4 * g.region_rows + 2) * (4 * g.region_columns + 2)
    batch = min(g.transform_rows or windows, windows)
    batches = ceil(windows / batch)
    # Reuse: K, microbatch, i; each microbatch changes weight plane contexts.
    # Recompute: K, i, microbatch; same weights, duplicated first-stage values.
    first_stage_rows = 4 if g.stage_policy == "reuse" else 2
    context_repeats = batches if g.stage_policy == "reuse" else 1
    components = dict(
        resident_source=input_pixels * source_channels * g.source_word_bytes,
        source_exponents=(
            input_pixels * (source_channels // 128) * 2
            if g.source_word_bytes == 1
            else 0
        ),
        common_window_exponents=windows * k_groups * 2,
        resident_plane_weights=k_groups * 256 * 128,
        resident_weight_steps=k_groups * 128 * 4,
        first_stage_source=first_stage_rows * batch * 256 * g.transform_word_bytes,
        transformed_coordinate=batch * 256 * g.transform_word_bytes,
        argument_scratch=g.argument_scratch_bytes,
    )
    vector_plane = windows * 128 * 4
    # Full vertical storage reserved up front: conservative, no aliasing claim.
    result = dict(
        retained_vertical=8 * vector_plane,
        current_column=4 * vector_plane,
        digit_and_retirement_scratch=2 * batch * 128 * 4,
        result_scratch=g.result_scratch_bytes,
    )
    return dict(
        regions=regions,
        f2_windows=windows,
        source_pixels=input_pixels,
        k_groups=k_groups,
        transform_rows=batch,
        transform_microbatches=batches,
        stage_policy=g.stage_policy,
        n_panels=ceil(g.outputs / 128),
        argument_components=components,
        result_components=result,
        argument_peak_bytes=sum(components.values()),
        result_peak_bytes=sum(result.values()),
        final_output_bytes=16 * regions * g.outputs * 4,
        prepared_plane_programming_events=16
        * k_groups
        * ceil(g.outputs / 128)
        * context_repeats,
        prepared_weight_code_bytes=16
        * k_groups
        * ceil(g.outputs / 128)
        * 256
        * 128
        * context_repeats,
        source_transform_adds=(32 if g.stage_policy == "reuse" else 48)
        * windows
        * g.channels
        * ceil(g.outputs / 128),
        source_transform_value_reads=(32 if g.stage_policy == "reuse" else 64)
        * windows
        * g.channels
        * ceil(g.outputs / 128),
        materialized_all_plane_product_bytes=16 * vector_plane,
        contains_hardware_timing_or_energy=False,
    )


def inverse_columns(partial, *, groups, windows, outputs):
    """Numerical oracle for the declared loop nest, with bounded live columns.

    `partial(i,j,k)` supplies one already scaled FP32 coordinate product. General
    matrix multiplication is used only to replay the fixed inverse add graph, not
    as an extra controller operation. Provider/shape-specific FP32 association must
    be tested against the chosen materialized backend; algebra alone is insufficient.
    The returned full tensor is an output sink, not retained result-memory state.
    """
    if any(type(x) is not int or x < 1 for x in (groups, windows, outputs)):
        raise ValueError("positive group/window/output dimensions required")
    a = torch.tensor([[1, 1, 1, 0], [0, 1, -1, -1]], dtype=torch.float32)
    vertical = torch.empty((windows, outputs, 2, 4), dtype=torch.float32)
    for column in range(4):
        current = torch.empty((windows, outputs, 4, 1), dtype=torch.float32)
        for group in range(groups):
            for row in range(4):
                value = partial(row, column, group)
                if value.dtype != np.float32 or value.shape != (windows, outputs):
                    raise ValueError("provider must return one FP32 coordinate matrix")
                if group == 0:
                    current[:, :, row, 0] = torch.from_numpy(value)
                else:
                    current[:, :, row, 0] += torch.from_numpy(value)
        vertical[:, :, :, column : column + 1] = a @ current
    del current
    return (vertical @ a.T).numpy()
