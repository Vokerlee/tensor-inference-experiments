"""Conditional single-context weight-stationary matrix residency ledger.

Separates backing->argument, argument->array weight programming, and result
feedback. Ordered K blocks preserve the declared reduction order. Counts are
logical bytes/actions, not bank transactions, hardware cycles or energy.
The contract assumes a weight-stationary K-block/N-panel array with one active
RHS context; another matrix organization requires a different contract.
"""

from dataclasses import asdict, dataclass

import numpy as np

from operand_replacement import audit_slots, replacement_trace


@dataclass(frozen=True)
class StatePlan:
    mode: str
    row_tile: int
    local_reserved_bytes: int
    secondary_reserved_bytes: int = 0
    codec_staging_bytes: int = 0
    dedicated_state_bytes: int = 0


def pooled_fast_bytes(quads, word_bytes=512):
    if quads == 0:
        return 0
    fast_slots = (quads + 15) // 16
    return 3 * quads * word_bytes + fast_slots * word_bytes + 20 * quads + 8


def state_plan(mode, rows, result_bytes, *, n_panel=128):
    if any(type(x) is not int or x <= 0 for x in (rows, result_bytes, n_panel)):
        raise ValueError("positive integer geometry required")
    word_bytes = n_panel * 4
    if mode == "dedicated":
        tile = min(rows, 128)
        return StatePlan(mode, tile, 0, dedicated_state_bytes=128 * word_bytes)
    if mode == "raw":
        tile = min(rows, result_bytes // word_bytes)
        if not tile:
            raise ValueError("result budget cannot hold one raw vector")
        return StatePlan(mode, tile, tile * word_bytes)
    if mode != "pooled":
        raise ValueError("unknown accumulator placement")
    lower, upper = 0, min((rows + 3) // 4, result_bytes // (3 * word_bytes))
    while lower < upper:
        middle = (lower + upper + 1) // 2
        if pooled_fast_bytes(middle, word_bytes) <= result_bytes:
            lower = middle
        else:
            upper = middle - 1
    if not lower:
        raise ValueError("result budget cannot hold one pooled slab")
    fast_slots = (lower + 15) // 16
    return StatePlan(
        mode,
        min(rows, 4 * lower),
        pooled_fast_bytes(lower, word_bytes),
        secondary_reserved_bytes=(lower - fast_slots) * word_bytes,
        codec_staging_bytes=4 * word_bytes + 16,
    )


def ledger(
    *,
    m,
    k,
    n,
    result_bytes,
    argument_bytes,
    mode,
    staging_rows,
    scale_location,
    replacement,
    n_panel=128,
    k_block=256,
):
    if any(type(x) is not int or x <= 0 for x in (m, k, n, argument_bytes, k_block)):
        raise ValueError("positive integer matrix geometry required")
    if k % k_block or n % n_panel:
        raise ValueError("this ledger requires complete K blocks and N panels")
    plan = state_plan(mode, m, result_bytes, n_panel=n_panel)
    tiles = (m + plan.row_tile - 1) // plan.row_tile
    if staging_rows == "whole-tile":
        stage = plan.row_tile
    elif type(staging_rows) is int and staging_rows > 0:
        stage = min(plan.row_tile, staging_rows)
    else:
        raise ValueError("positive LHS staging rows or whole-tile required")
    if scale_location not in ("argument", "separate-control"):
        raise ValueError("unknown operand scale location")
    groups, panels = k // k_block, n // n_panel
    # Counterfactual INT8 operands, two-byte POT grid header per vector/group.
    lhs_data = stage * k_block
    scale_workspace = 2 * (stage + groups)
    scale_argument = scale_workspace if scale_location == "argument" else 0
    group_bytes = k_block * n_panel
    free = argument_bytes - lhs_data - scale_argument
    capacity = min(groups, free // group_bytes)
    if capacity < 1:
        raise ValueError("argument budget has no streaming RHS slot")
    if groups * tiles > 1_000_000:
        raise ValueError("operand trace exceeds bounded analysis size")
    references = np.tile(np.arange(groups, dtype=np.int32), tiles)
    # With one active RHS context, every K-group switch programs the array.
    # A single-group operator may retain that same context across row tiles.
    program = np.ones(len(references), dtype=bool)
    program[1:] = references[1:] != references[:-1]
    argument_references = references[program]
    protected = tuple(range(capacity - 1)) if replacement == "pinned" else ()
    trace = replacement_trace(
        argument_references, capacity, policy=replacement, protected=protected
    )
    misses = audit_slots(
        argument_references, capacity, trace, allow_cold_miss=replacement == "cold"
    )
    if replacement == "pinned":
        expected = (
            groups
            if capacity >= groups
            else groups + (tiles - 1) * (groups - capacity + 1)
        )
        if misses != expected:
            raise ValueError("pinned trace differs from independent reuse formula")
    occupancy = lhs_data + scale_argument + capacity * group_bytes
    if occupancy > argument_bytes:
        raise ValueError("argument reservation exceeds its budget")
    raw_feedback = 2 * (groups - 1) * m * n * 4
    near_core = mode == "dedicated"
    feedback_control16 = (
        0 if mode != "pooled" else 2 * (groups - 1) * ((m + 3) // 4) * panels * 16
    )
    result = dict(
        M=m,
        K=k,
        N=n,
        K_block=k_block,
        N_panel=n_panel,
        state_plan=asdict(plan),
        row_tiles=tiles,
        lhs_staging_rows=stage,
        operand_scale_location=scale_location,
        replacement=replacement,
        result_budget_bytes=result_bytes,
        argument_budget_bytes=argument_bytes,
        lhs_argument_data_reserved_bytes=lhs_data,
        argument_scale_reserved_bytes=scale_argument,
        separate_scale_control_reserved_bytes=scale_workspace - scale_argument,
        rhs_group_bytes=group_bytes,
        rhs_group_capacity=capacity,
        rhs_argument_reserved_bytes=capacity * group_bytes,
        argument_total_reserved_bytes=occupancy,
        rhs_backing_fetches_per_N_panel=misses,
        rhs_backing_to_argument_bytes=misses * group_bytes * panels,
        rhs_argument_to_array_programming_bytes=len(argument_references)
        * group_bytes
        * panels,
        rhs_array_programming_events=len(argument_references) * panels,
        array_active_RHS_context_bytes=group_bytes,
        lhs_backing_to_argument_data_bytes=m * k * panels,
        lhs_argument_to_array_data_bytes=m * k * panels,
        lhs_scale_feed_bytes=2 * m * groups * panels,
        rhs_scale_header_bytes_once_per_N_panel=2 * groups * panels,
        final_fp32_output_bytes=m * n * 4,
        raw_fp32_feedback_inventory_bytes=raw_feedback,
        result_sram_feedback_raw_bytes=0 if near_core else raw_feedback,
        dedicated_accumulator_feedback_bytes=raw_feedback if near_core else 0,
        pooled_all_compact_feedback_data_bytes=(
            raw_feedback * 3 // 4 if mode == "pooled" else None
        ),
        pooled_all_raw_feedback_combined_data_bytes=(
            raw_feedback if mode == "pooled" else None
        ),
        pooled_control16_feedback_bytes=feedback_control16,
        scalar_cross_K_additions=(groups - 1) * m * n,
        scalar_partial_rescales=groups * m * n,
        codec_scalar_admission_queries=(groups - 1) * m * n if mode == "pooled" else 0,
        integer_MACs=m * n * k,
        LHS_vector_issues=m * groups * panels,
        scope="Conditional WS single-context mapping; logical bytes, not measured hardware",
    )
    return result, argument_references, trace
