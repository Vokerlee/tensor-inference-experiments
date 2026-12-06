"""Conditional feeder-side BF16-to-producer-I8 Winograd schedules.

BF16 remains in general memory for other readers. Each source ingress is recoded
locally, so no unearned general-memory format/storage saving is attributed here.
Global format conversion is a separate lifetime and quality contract.
"""

from dataclasses import asdict, dataclass
from math import ceil

from joint_raw_winograd import Policy, argument_layout, axis_inventory, weight_contract
from raw_winograd_retention import arena
from winograd_representation_actions import (
    actions,
    common_actions,
    nondominated,
    weight_counts,
)


@dataclass(frozen=True)
class ProducerPolicy:
    source: str = "retained"
    loop: str = "cohort"
    weights: str = "padded"
    cache: str = "mru"
    source_layout: str = "compact"
    headers: str = "source"

    def __post_init__(self):
        self.base()
        if (
            self.cache not in ("cold", "mru")
            or self.source_layout not in ("compact", "padded128")
            or self.headers not in ("source", "current")
        ):
            raise ValueError(
                "declared cache, source layout and common-header policy required"
            )

    def base(self):
        return Policy(self.source, "stream", self.loop, self.weights, self.cache)


def fixed_arguments(shape, windows, pixels, policy, line_bytes):
    groups = ceil(shape.channels / 256)
    k = min(shape.channels, 256)
    channels = shape.channels if policy.source == "retained" else k
    stored = (
        channels if policy.source_layout == "compact" else ceil(channels / 128) * 128
    )
    header_groups = (
        groups if policy.source == "retained" and policy.headers == "source" else 1
    )
    return dict(
        source_codes=pixels * stored,
        source_pixel_exponents=2 * pixels * ceil(channels / 128),
        common_window_exponents=2 * windows * header_groups,
        transform_scratch=4 * k,
        digit_rows=2 * k,
        returned_exponent_fifo=2 * windows,
        returned_presence_masks=ceil(windows / 4),
        bf16_ingress_recode_buffer=256,
        weight_expansion_staging=weight_contract(shape, policy.base())[
            "expansion_staging_bytes"
        ],
        frontend_control=4096,
        im2col_argument_reserve=line_bytes,
    )


def source_passes(cohorts, groups, panels, policy):
    return (
        1
        if (policy.source == "retained" or groups == 1)
        and (policy.loop == "cohort" or cohorts == 1)
        else panels
    )


def row_actions(shape, policy, counts, y, x, *, parts):
    if parts not in (1, 2):
        raise ValueError(
            "one/two-part conditional envelope required, not sampled full-image rates"
        )
    c, groups, panels = shape.channels, counts["groups"], counts["panels"]
    windows = ceil(shape.height / 2) * ceil(shape.width / 2)
    passes = source_passes(counts["cohorts"], groups, panels, policy)
    header_passes = panels if policy.headers == "current" and groups > 1 else passes
    pixels = y[3] * x[3] * passes
    stored_c = c if policy.source_layout == "compact" else ceil(c / 128) * 128
    encode_values, encode_groups = pixels * c, pixels * ceil(c / 128)
    coordinate_rows = 16 * windows * groups * panels
    source_values = 64 * windows * c * panels
    scans = 16 * windows * c * header_passes
    vectors = coordinate_rows
    return actions(
        **common_actions(shape, counts, parts=parts),
        gm_raw_read_bytes=2 * encode_values,
        int16_transform_additions=48 * windows * c * panels,
        source_i8_value_reads=source_values + scans,
        source_scale_header_reads=64 * windows * ceil(c / 128) * panels
        + 16 * windows * ceil(c / 128) * header_passes,
        source_empty_scan_values=scans,
        common_header_minmax_comparisons=32 * windows * ceil(c / 128) * header_passes,
        common_header_read_cells=coordinate_rows,
        common_header_write_cells=windows * groups * header_passes,
        source_encoding_abs_values=encode_values,
        source_encoding_values=encode_values,
        source_encoding_groups=encode_groups,
        source_encoding_comparisons=encode_values - encode_groups,
        integer_abs_values=16 * windows * c * panels,
        exact_coordinate_or_values=16 * windows * c * panels,
        integer_normalization_values=16 * windows * c * panels,
        digit_presence_values=32 * windows * c * panels,
        exact_coordinate_ctz_rows=coordinate_rows,
        integer_alignment_values=source_values,
        integer_digit_split_values=16 * windows * c * panels,
        rowmask_write_bits=2 * coordinate_rows,
        rowmask_read_bits=2 * coordinate_rows,
        fp32_epilogue_multiplications=vectors * 128,
        fp32_pot_shifts=parts * vectors * 128,
        fp32_pair_additions=(parts - 1) * vectors * 128,
        source_arg_code_write_bytes=pixels * stored_c,
        source_arg_header_write_bytes=2 * encode_groups,
        operand_code_buffer_write_bytes=32 * windows * c * panels,
        operand_step_buffer_write_bytes=2 * coordinate_rows,
        operand_step_buffer_read_bytes=2 * coordinate_rows,
    )


def frontier(
    shape,
    policy,
    *,
    argument_budget=2 * 1024**2,
    result_budget=2 * 1024**2,
    line_bytes=0
):
    if min(argument_budget, result_budget) < 1 or line_bytes < 0:
        raise ValueError("positive budgets/nonnegative im2col reserve required")
    bank = weight_contract(shape, policy.base())
    groups, panels = ceil(shape.channels / 256), shape.outputs // 128
    distinct = 16 * groups * (panels if policy.loop == "cohort" else 1)
    limit = (result_budget - 5120) // (6 * 128 * 4)
    rows = []
    for y in axis_inventory(shape.height):
        if y[0] > limit:
            break
        for x in axis_inventory(shape.width):
            m = y[0] * x[0]
            if m > limit:
                break
            pixels = y[2] * x[2]
            fixed = fixed_arguments(shape, m, pixels, policy, line_bytes)
            _, total = arena(fixed)
            upper = min(
                distinct,
                max(0, (argument_budget - total) // (bank["code_bytes"] + 520)),
            )
            slots = min(1, upper) if policy.cache == "cold" else upper
            while slots and argument_layout(fixed, bank, slots)[1] > argument_budget:
                slots -= 1
            if not slots:
                continue
            counts = weight_counts(shape, policy, y[1] * x[1], slots, bank)
            row = dict(
                tile_windows=[y[0], x[0]],
                windows=m,
                source_pixels=pixels,
                argument_reserved_bytes=argument_layout(fixed, bank, slots)[1],
                result_reserved_bytes=24 * m * 128 + 5120,
                **counts,
            )
            row["actions"] = row_actions(shape, policy, counts, y, x, parts=1)
            row["two_part_actions"] = row_actions(shape, policy, counts, y, x, parts=2)
            rows.append(row)
    kept = nondominated(rows)
    for row in kept:
        fixed = fixed_arguments(
            shape, row["windows"], row["source_pixels"], policy, line_bytes
        )
        row["arguments"], size = argument_layout(fixed, bank, row["cache_slots"])
        assert size == row["argument_reserved_bytes"] <= argument_budget
        assert row["result_reserved_bytes"] <= result_budget
    return dict(
        representation="producer-local-recode",
        shape=asdict(shape),
        policy=asdict(policy),
        argument_budget=argument_budget,
        result_budget=result_budget,
        line_bytes=line_bytes,
        weight_contract=bank,
        candidate_count=len(rows),
        frontier=kept,
        digit_envelope="all rows have one nonzero part; optionally a second on every row; no full-image sample extrapolation",
    )
