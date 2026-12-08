"""Capacity/action controls for prepared rows shared across N128 panels.

These are known loop/cache alternatives, not physical schedules or energy
estimates. Each N panel keeps its original K/column arithmetic order. A retained
row cache is required to preserve context-outer, spatial-row-inner programming.
"""

from math import ceil

from joint_raw_winograd import (
    Policy,
    argument_layout,
    cyclic_mru_misses,
    fixed_arguments,
    inventory,
    weight_contract,
)
from raw_winograd_retention import arena
from winograd_representation_actions import raw_actions


EXTRA_ACTIONS = (
    "operand_code_buffer_read_bytes",
    "prepared_exponent_write_bytes",
    "prepared_exponent_read_bytes",
    "prepared_mask_write_bits",
    "prepared_mask_read_bits",
)


def validate(shape, block, loop):
    if (
        type(block) is not int
        or block < 1
        or shape.outputs % 128
        or (shape.outputs // 128) % block
        or shape.channels % 256
        or loop not in ("cohort", "panel")
    ):
        raise ValueError(
            "aligned K256/N128 domains and a dividing panel block required"
        )


def result_bytes(windows, block, *, paired=False):
    """Independent six-plane/control arenas; shared serialized retirement/pair."""
    return block * (3072 * windows + 4096) + 512 + (512 if paired else 0)


def place_arguments(fixed, bank, distinct, budget):
    slots = min(
        distinct,
        max(0, (budget - arena(fixed)[1]) // (bank["code_bytes"] + 520)),
    )
    while slots and argument_layout(fixed, bank, slots)[1] > budget:
        slots -= 1
    if not slots:
        return None
    layout, size = argument_layout(fixed, bank, slots)
    return slots, layout, size


def context_domains(shape, loop, block):
    distinct = 16 * (shape.channels // 256)
    return (
        (distinct * block, shape.outputs // 128 // block)
        if loop == "panel"
        else (distinct * (shape.outputs // 128), 1)
    )


def weight_counts(shape, loop, block, cohorts, slots, bank):
    distinct, phases = context_domains(shape, loop, block)
    fetches = phases * cyclic_mru_misses(distinct, cohorts, slots)
    contexts = 16 * (shape.channels // 256) * (shape.outputs // 128) * cohorts
    return dict(
        cohorts=cohorts,
        groups=shape.channels // 256,
        panels=shape.outputs // 128,
        cache_slots=slots,
        distinct_contexts_per_phase=distinct,
        cache_phases=phases,
        weight_fetches=fetches,
        general_weight_code_bytes=fetches * bank["code_bytes"],
        general_weight_scale_bytes=fetches * 512,
        array_context_activations=contexts,
        array_program_code_bytes=contexts * bank["program_code_bytes"],
        weight_scale_context_service_bytes=contexts * 512,
        weight_expansion_write_bytes=contexts * bank["expansion_staging_bytes"],
        weight_cache_tag_writes=fetches + slots * phases,
    )


def raw_point(shape, source, loop, layout, block, y, x, *, budget=2 * 1024**2):
    validate(shape, block, loop)
    if layout not in ("column", "coordinate", "stream") or (
        layout == "stream" and block != 1
    ):
        raise ValueError("N sharing requires a retained column or coordinate-row cache")
    policy = Policy(
        source, "column" if layout == "column" else "stream", loop, "padded", "mru"
    )
    windows, pixels = y[0] * x[0], y[2] * x[2]
    reserved = result_bytes(windows, block)
    if reserved > budget:
        return None
    fixed = fixed_arguments(shape, windows, pixels, policy, 0)
    if layout == "coordinate":
        fixed["operand_codes"] = windows * 256
        fixed["operand_steps_or_fifo"] = 4 * windows
    bank = weight_contract(shape, policy)
    placed = place_arguments(
        fixed, bank, context_domains(shape, loop, block)[0], budget
    )
    if placed is None:
        return None
    slots, arguments, size = placed
    counts = inventory(shape, policy, y, x, slots, bank)
    counts.update(weight_counts(shape, loop, block, y[1] * x[1], slots, bank))
    passes = counts["panels"] // block
    if (source == "retained" or counts["groups"] == 1) and (
        loop == "cohort" or counts["cohorts"] == 1
    ):
        passes = 1
    counts.update(
        source_passes=passes,
        general_source_bytes=2 * y[3] * x[3] * shape.channels * passes,
    )
    for name in (
        "frontend_scalar_additions",
        "frontend_source_value_reads",
        "frontend_abs_values",
        "frontend_maximum_comparisons",
        "frontend_scale_rows",
        "frontend_division_values",
    ):
        assert counts[name] % block == 0
        counts[name] //= block
    actions = raw_actions(shape, counts)
    extra = dict.fromkeys(EXTRA_ACTIONS, 0)
    extra["operand_code_buffer_read_bytes"] = (
        16
        * ceil(shape.height / 2)
        * ceil(shape.width / 2)
        * shape.channels
        * counts["panels"]
    )
    return dict(
        tile_windows=[y[0], x[0]],
        windows=windows,
        source_pixels=pixels,
        arguments=arguments,
        argument_reserved_bytes=size,
        result_reserved_bytes=reserved,
        **counts,
        actions=actions,
        extra_actions=extra,
    )
