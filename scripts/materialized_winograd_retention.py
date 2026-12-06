"""Bounded transformed-I8 staging, with persistent weights across both phases.

Preparation and consumption reuse transient argument space sequentially; cached
weight slots keep identical offsets. Stage capacity is an available subset of
64MiB, not a proof that the full graph and its other tensors fit there.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import ceil

from joint_raw_winograd import Policy, axis_inventory, weight_contract
from raw_winograd_retention import arena
from winograd_representation_actions import (
    actions,
    common_actions,
    nondominated,
    weight_counts,
)


@dataclass(frozen=True)
class MaterializedPolicy:
    preparation: str = "cohort"
    storage: str = "coordinate"
    weights: str = "padded"
    cache: str = "mru"

    def __post_init__(self):
        self.base()
        if (
            self.preparation
            not in ("window", "cap4", "cap8", "cap16", "cap32", "cohort")
            or self.storage not in ("coordinate", "retained", "argument")
            or self.cache not in ("cold", "mru")
        ):
            raise ValueError(
                "declared preparation, storage and cache controls required"
            )

    def base(self):
        return Policy("retained", "column", "cohort", self.weights, self.cache)

    @property
    def loop(self):
        return "cohort"


@lru_cache(maxsize=16384)
def preparation_axis(pixels, consumer_tile, preparation):
    windows = ceil(pixels / 2)
    cap = (
        consumer_tile
        if preparation == "cohort"
        else (1 if preparation == "window" else int(preparation.removeprefix("cap")))
    )
    spans = []
    lengths = []
    for start in range(0, windows, consumer_tile):
        stop = min(start + consumer_tile, windows)
        for first in range(start, stop, cap):
            last = min(first + cap, stop)
            lengths.append(last - first)
            spans.append(min(2 * last + 1, pixels) - max(2 * first - 1, 0))
    return max(lengths), max(spans), sum(spans)


def phase_fixed(shape, windows, prep_m, prep_pixels, policy, line_bytes):
    k = min(shape.channels, 256)
    prepare = dict(
        raw_bf16_k_source=2 * prep_pixels * k,
        prepared_column_codes=4 * prep_m * k,
        prepared_column_steps=16 * prep_m,
        transform_scratch=16 * k,
        phase_control=4096,
        im2col_argument_reserve=line_bytes,
    )
    local = policy.storage == "argument"
    retain = policy.storage in ("retained", "argument")
    consume = dict(
        operand_codes=(
            0 if local else (16 * windows * shape.channels if retain else windows * k)
        ),
        operand_steps_or_fifo=(
            0
            if local
            else (64 * windows * ceil(shape.channels / 256) if retain else 4 * windows)
        ),
        weight_expansion_staging=weight_contract(shape, policy.base())[
            "expansion_staging_bytes"
        ],
        phase_control=4096,
        im2col_argument_reserve=line_bytes,
    )
    if local:
        for fixed in (prepare, consume):
            fixed["retained_transform_codes"] = 16 * windows * shape.channels
            fixed["retained_transform_steps"] = (
                64 * windows * ceil(shape.channels / 256)
            )
    return prepare, consume


def phases(prepare, consume, bank, slots):
    persistent = dict(
        cached_weight_codes=slots * bank["code_bytes"],
        cached_weight_steps=slots * 512,
        weight_slot_directory=8 * slots,
    )
    for name in ("retained_transform_codes", "retained_transform_steps"):
        if name in prepare:
            assert prepare[name] == consume[name]
            persistent[name] = prepare[name]
    return {
        name: arena(
            dict(
                **persistent, **{k: v for k, v in fixed.items() if k not in persistent}
            )
        )
        for name, fixed in (("prepare", prepare), ("consume", consume))
    }


def row_actions(shape, policy, counts, prep_y, prep_x):
    c, groups, panels = shape.channels, counts["groups"], counts["panels"]
    windows = ceil(shape.height / 2) * ceil(shape.width / 2)
    pixels = prep_y[2] * prep_x[2]
    local = policy.storage == "argument"
    read_passes = 1 if policy.storage in ("retained", "argument") else panels
    codes, steps = 16 * windows * c, 64 * windows * groups
    vectors = 16 * windows * groups * panels
    return actions(
        **common_actions(shape, counts),
        gm_raw_read_bytes=2 * pixels * c,
        gm_transform_code_write_bytes=0 if local else codes,
        gm_transform_step_write_bytes=0 if local else steps,
        gm_transform_code_read_bytes=0 if local else codes * read_passes,
        gm_transform_step_read_bytes=0 if local else steps * read_passes,
        fp32_transform_additions=32 * windows * c,
        source_bf16_value_reads=32 * windows * c,
        post_scale_rows=16 * windows * groups,
        post_fp32_division_values=16 * windows * c,
        post_abs_values=16 * windows * c,
        post_max_comparisons=16 * windows * (c - groups),
        fp32_epilogue_multiplications=2 * vectors * 128,
        source_arg_code_write_bytes=2 * pixels * c,
        operand_code_buffer_write_bytes=codes * (1 + read_passes),
        operand_step_buffer_write_bytes=steps * (1 + read_passes),
        operand_step_buffer_read_bytes=4 * vectors + steps,
    )


def frontier(
    shape,
    policy,
    *,
    argument_budget=2 * 1024**2,
    result_budget=2 * 1024**2,
    line_bytes=0,
    stage_budget=64 * 1024**2
):
    if (
        min(argument_budget, result_budget, stage_budget) < 1
        or stage_budget > 64 * 1024**2
        or line_bytes < 0
    ):
        raise ValueError(
            "positive budgets, stage <=64MiB and nonnegative line reserve required"
        )
    bank = weight_contract(shape, policy.base())
    distinct = 16 * ceil(shape.channels / 256) * (shape.outputs // 128)
    limit = (result_budget - 4608) // (6 * 128 * 4)
    rows = []
    for y in axis_inventory(shape.height):
        if y[0] > limit:
            break
        for x in axis_inventory(shape.width):
            m = y[0] * x[0]
            if m > limit:
                break
            stage, stage_size = (
                ({}, 0)
                if policy.storage == "argument"
                else arena(
                    dict(
                        transformed_codes=16 * m * shape.channels,
                        transformed_steps=64 * m * ceil(shape.channels / 256),
                        stage_control=4096,
                    )
                )
            )
            if stage_size > stage_budget:
                continue
            pixels = y[2] * x[2]
            py = preparation_axis(shape.height, y[0], policy.preparation)
            px = preparation_axis(shape.width, x[0], policy.preparation)
            prep_m, prep_pixels = py[0] * px[0], py[1] * px[1]
            prepare, consume = phase_fixed(
                shape, m, prep_m, prep_pixels, policy, line_bytes
            )
            base = max(arena(prepare)[1], arena(consume)[1])
            upper = min(
                distinct, max(0, (argument_budget - base) // (bank["code_bytes"] + 520))
            )
            slots = min(1, upper) if policy.cache == "cold" else upper
            while (
                slots
                and max(s for _, s in phases(prepare, consume, bank, slots).values())
                > argument_budget
            ):
                slots -= 1
            if not slots:
                continue
            counts = weight_counts(shape, policy, y[1] * x[1], slots, bank)
            row = dict(
                tile_windows=[y[0], x[0]],
                windows=m,
                source_pixels=pixels,
                preparation_windows=prep_m,
                preparation_source_pixels=prep_pixels,
                argument_reserved_bytes=max(
                    s for _, s in phases(prepare, consume, bank, slots).values()
                ),
                result_reserved_bytes=24 * m * 128 + 4608,
                general_stage_reserved_bytes=stage_size,
                **counts,
            )
            row["actions"] = row_actions(shape, policy, counts, py, px)
            rows.append(row)
    kept = nondominated(rows)
    for row in kept:
        fixed = phase_fixed(
            shape,
            row["windows"],
            row["preparation_windows"],
            row["preparation_source_pixels"],
            policy,
            line_bytes,
        )
        layouts = phases(*fixed, bank, row["cache_slots"])
        row["phases"] = {
            key: dict(arguments=layout, reserved_bytes=size)
            for key, (layout, size) in layouts.items()
        }
        row["general_stage"], size = (
            ({}, 0)
            if policy.storage == "argument"
            else arena(
                dict(
                    transformed_codes=16 * row["windows"] * shape.channels,
                    transformed_steps=64 * row["windows"] * ceil(shape.channels / 256),
                    stage_control=4096,
                )
            )
        )
        assert size == row["general_stage_reserved_bytes"] <= stage_budget
        assert row["result_reserved_bytes"] <= result_budget
        for name in (
            "cached_weight_codes",
            "cached_weight_steps",
            "weight_slot_directory",
            *(
                ["retained_transform_codes", "retained_transform_steps"]
                if policy.storage == "argument"
                else []
            ),
        ):
            assert (
                row["phases"]["prepare"]["arguments"][name]
                == row["phases"]["consume"]["arguments"][name]
            )
    return dict(
        representation="materialized-transform",
        shape=asdict(shape),
        policy=asdict(policy),
        argument_budget=argument_budget,
        result_budget=result_budget,
        line_bytes=line_bytes,
        available_general_stage_budget=stage_budget,
        weight_contract=bank,
        candidate_count=len(rows),
        frontier=kept,
    )
