"""Conditional source/frontend/weight-residency schedules for raw post8 F2.

All policies use the verified six-plane receiver. Counts describe explicit
semantic loops and aligned buffers, not clocks, physical banks or energy.
Compact/live programming is a counterfactual ISA control, not confirmed support.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import ceil

import numpy as np

from array_evidence_audit import array_identity
from operand_replacement import audit_slots, replacement_trace
from raw_winograd_retention import Shape, arena, axis_parts, result_bytes


FRONTIER_AXES = (
    "general_source_bytes",
    "general_weight_code_bytes",
    "general_weight_scale_bytes",
    "array_context_activations",
    "array_program_code_bytes",
    "weight_expansion_write_bytes",
    "frontend_scalar_additions",
    "frontend_source_value_reads",
    "weight_cache_tag_writes",
)


@dataclass(frozen=True)
class Policy:
    source: str = "retained"
    frontend: str = "column"
    loop: str = "cohort"
    weights: str = "padded"
    cache: str = "pinned"

    def __post_init__(self):
        for value, options in (
            (self.source, ("retained", "stripe")),
            (self.frontend, ("column", "stream")),
            (self.loop, ("cohort", "panel")),
            (self.weights, ("padded", "compact-expanded", "live")),
            (self.cache, ("cold", "pinned", "mru")),
        ):
            if value not in options:
                raise ValueError("unsupported joint schedule contract")


def weight_contract(shape, policy):
    if shape.outputs % 128:
        raise ValueError("this equal-sized cache model requires complete N128 panels")
    if policy.weights != "padded" and shape.channels > 256 and shape.channels % 256:
        raise ValueError(
            "compact unequal K-tail banks require a variable-size cache model"
        )
    code = 32768 if policy.weights == "padded" else min(shape.channels, 256) * 128
    expansion = 32768 if policy.weights == "compact-expanded" and code < 32768 else 0
    return dict(
        code_bytes=code,
        step_bytes=512,
        program_code_bytes=code if policy.weights == "live" else 32768,
        expansion_staging_bytes=expansion,
    )


def fixed_arguments(shape, windows, pixels, policy, line_bytes):
    k = min(shape.channels, 256)
    column = policy.frontend == "column"
    return dict(
        raw_bf16_source=2
        * pixels
        * (shape.channels if policy.source == "retained" else k),
        operand_codes=4 * windows * k if column else k,
        operand_steps_or_fifo=16 * windows if column else 4 * windows,
        transform_scratch=16 * k if column else 8 * k,
        weight_expansion_staging=weight_contract(shape, policy)[
            "expansion_staging_bytes"
        ],
        frontend_control=4096,
        im2col_argument_reserve=line_bytes,
    )


def argument_layout(fixed, bank, slots):
    return arena(
        dict(
            **fixed,
            cached_weight_codes=slots * bank["code_bytes"],
            cached_weight_steps=slots * bank["step_bytes"],
            weight_slot_directory=8 * slots,
        )
    )


def capacity(shape, windows, pixels, policy, argument_budget, line_bytes):
    bank = weight_contract(shape, policy)
    fixed = fixed_arguments(shape, windows, pixels, policy, line_bytes)
    _, fixed_bytes = arena(fixed)
    groups, panels = ceil(shape.channels / 256), shape.outputs // 128
    distinct = 16 * groups * (panels if policy.loop == "cohort" else 1)
    upper = min(
        distinct,
        max(
            0,
            (argument_budget - fixed_bytes)
            // (bank["code_bytes"] + bank["step_bytes"] + 8),
        ),
    )
    slots = min(1, upper) if policy.cache == "cold" else upper
    while slots and argument_layout(fixed, bank, slots)[1] > argument_budget:
        slots -= 1
    return slots, fixed, bank


def pinned_misses(distinct, passes, slots):
    if min(distinct, passes, slots) < 1:
        raise ValueError("positive contexts, passes and cache slots required")
    return (
        distinct
        if slots >= distinct
        else distinct + (passes - 1) * (distinct - slots + 1)
    )


def cyclic_mru_misses(distinct, passes, slots):
    """Cold cyclic scan, equal-sized blocks: MRU attains the MIN miss count.

    After the first D distinct requests, the retained set contains the next
    S-1 symbols and the previous symbol. Each D-1-request period has S-1 hits
    followed by D-S misses; its retained-set order rotates. Infinite-period
    eviction remains a valid finite-horizon MIN choice when dead items tie.
    This is a specialization of established scan replacement, not a new policy.
    """
    if min(distinct, passes, slots) < 1:
        raise ValueError("positive contexts, passes and cache slots required")
    if slots >= distinct or distinct == 1:
        return distinct
    periods, remainder = divmod(distinct * (passes - 1), distinct - 1)
    return distinct + periods * (distinct - slots) + max(0, remainder - slots + 1)


@lru_cache(maxsize=32)
def axis_inventory(pixels):
    result = []
    for tile in range(1, ceil(pixels / 2) + 1):
        parts = axis_parts(pixels, tile)
        result.append(
            (
                tile,
                len(parts),
                max(p["source_pixels"] for p in parts),
                sum(p["source_pixels"] for p in parts),
            )
        )
    return tuple(result)


def inventory(shape, policy, y, x, slots, bank):
    groups, panels = ceil(shape.channels / 256), shape.outputs // 128
    cohorts = y[1] * x[1]
    distinct = 16 * groups * (panels if policy.loop == "cohort" else 1)
    phases = 1 if policy.loop == "cohort" else panels
    misses = (
        cohorts * distinct
        if policy.cache == "cold"
        else (cyclic_mru_misses if policy.cache == "mru" else pinned_misses)(
            distinct, cohorts, slots
        )
    )
    fetches = phases * misses
    contexts = cohorts * 16 * groups * panels
    # A sole stripe is the whole source and can remain across N panels.
    # A sole retained cohort can likewise survive a panel-first outer loop.
    source_passes = panels
    if policy.loop == "cohort" and (policy.source == "retained" or groups == 1):
        source_passes = 1
    elif cohorts == 1 and (policy.source == "retained" or groups == 1):
        source_passes = 1
    windows = ceil(shape.height / 2) * ceil(shape.width / 2)
    stream = policy.frontend == "stream"
    return dict(
        cohorts=cohorts,
        groups=groups,
        panels=panels,
        cache_slots=slots,
        distinct_contexts_per_phase=distinct,
        cache_phases=phases,
        weight_fetches=fetches,
        source_passes=source_passes,
        general_source_bytes=2 * y[3] * x[3] * shape.channels * source_passes,
        general_weight_code_bytes=fetches * bank["code_bytes"],
        general_weight_scale_bytes=fetches * bank["step_bytes"],
        array_context_activations=contexts,
        array_program_code_bytes=contexts * bank["program_code_bytes"],
        weight_scale_context_service_bytes=contexts * 512,
        weight_expansion_write_bytes=contexts * bank["expansion_staging_bytes"],
        generated_zero_weight_bytes=(
            contexts * (32768 - bank["code_bytes"])
            if bank["expansion_staging_bytes"]
            else 0
        ),
        weight_cache_tag_writes=fetches + slots * phases,
        frontend_scalar_additions=(48 if stream else 32)
        * windows
        * shape.channels
        * panels,
        frontend_source_value_reads=(64 if stream else 32)
        * windows
        * shape.channels
        * panels,
        frontend_abs_values=16 * windows * shape.channels * panels,
        frontend_maximum_comparisons=16 * windows * (shape.channels - groups) * panels,
        frontend_scale_rows=16 * windows * groups * panels,
        frontend_division_values=16 * windows * shape.channels * panels,
        dense_input_vectors=16 * windows * groups * panels,
        matrix_lhs_payload_bytes=16 * windows * groups * panels * 256,
        matrix_output_payload_bytes=16 * windows * groups * panels * 512,
        useful_integer_macs=16 * windows * shape.channels * shape.outputs,
        padded_integer_macs=16 * windows * groups * panels * 256 * 128,
        receiver_float_additions=(28 * groups - 4) * windows * panels * 128,
        final_fp32_output_bytes=4 * shape.height * shape.width * shape.outputs,
    )


def pareto(rows):
    rows = sorted(
        rows,
        key=lambda row: tuple(row[a] for a in FRONTIER_AXES)
        + (row["argument_reserved_bytes"], *row["tile_windows"]),
    )
    kept = []
    for row in rows:
        if not any(all(old[a] <= row[a] for a in FRONTIER_AXES) for old in kept):
            kept.append(row)
    return kept


def frontier(
    shape,
    policy,
    *,
    argument_budget=2 * 1024**2,
    result_budget=2 * 1024**2,
    line_bytes=0,
):
    if min(argument_budget, result_budget) < 1 or line_bytes < 0:
        raise ValueError(
            "positive arena budgets and nonnegative line reservation required"
        )
    weight_contract(shape, policy)
    max_windows = (result_budget - 4096 - 512) // (6 * 128 * 4)
    rows = []
    for y in axis_inventory(shape.height):
        if y[0] > max_windows:
            break
        for x in axis_inventory(shape.width):
            m = y[0] * x[0]
            if m > max_windows:
                break
            pixels = y[2] * x[2]
            slots, fixed, bank = capacity(
                shape, m, pixels, policy, argument_budget, line_bytes
            )
            if not slots:
                continue
            reserved = argument_layout(fixed, bank, slots)[1]
            rows.append(
                dict(
                    tile_windows=[y[0], x[0]],
                    windows=m,
                    source_pixels=pixels,
                    argument_reserved_bytes=reserved,
                    result_reserved_bytes=result_bytes(m, "online6"),
                    **inventory(shape, policy, y, x, slots, bank),
                )
            )
    kept = pareto(rows)
    for row in kept:
        _, fixed, bank = capacity(
            shape,
            row["windows"],
            row["source_pixels"],
            policy,
            argument_budget,
            line_bytes,
        )
        layout, reserved = argument_layout(fixed, bank, row["cache_slots"])
        assert reserved == row["argument_reserved_bytes"] <= argument_budget
        assert row["result_reserved_bytes"] <= result_budget
        row["arguments"] = layout
    return dict(
        policy=asdict(policy),
        shape=asdict(shape),
        line_bytes=line_bytes,
        argument_budget=argument_budget,
        result_budget=result_budget,
        candidate_count=len(rows),
        frontier_axes=list(FRONTIER_AXES),
        frontier=kept,
    )


@lru_cache(maxsize=16384)
def trace_evidence(distinct, passes, slots, name):
    """Replay bounded physical slots, retaining only fingerprints and counters."""
    if distinct * passes > 1_000_000:
        raise ValueError("selected trace exceeds bounded replay")
    refs = np.tile(np.arange(distinct, dtype=np.int32), passes)
    protected = tuple(range(slots - 1)) if name == "pinned" and slots < distinct else ()
    trace = replacement_trace(refs, slots, policy=name, protected=protected)
    misses = audit_slots(refs, slots, trace, allow_cold_miss=name == "cold")
    return dict(
        misses=misses, references=array_identity(refs), trace=array_identity(trace)
    )


def audit_weight_trace(row, policy, bank):
    distinct, passes, slots = (
        row["distinct_contexts_per_phase"],
        row["cohorts"],
        row["cache_slots"],
    )
    actual = trace_evidence(distinct, passes, slots, policy.cache)
    misses = actual["misses"]
    assert misses * row["cache_phases"] == row["weight_fetches"]
    minimum = trace_evidence(distinct, passes, slots, "min")
    lower = minimum["misses"]
    assert lower <= misses
    if policy.cache == "mru":
        assert lower == misses
    return dict(
        references_per_phase=distinct * passes,
        phases=row["cache_phases"],
        actual_fetches=misses * row["cache_phases"],
        min_fetch_bound=lower * row["cache_phases"],
        min_general_weight_code_bytes=lower * row["cache_phases"] * bank["code_bytes"],
        min_general_weight_scale_bytes=lower * row["cache_phases"] * bank["step_bytes"],
        trace_evidence=actual,
        minimum_trace_evidence=minimum,
    )
