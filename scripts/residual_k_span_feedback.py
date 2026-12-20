"""Price complete FP32 reductions and K-span feedback on matching BF16 shapes."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from itertools import chain
from pathlib import Path

from residual_layer_placement import (
    ARGUMENT_CAPACITY, BANK_WORD, FP32_WORD, RHS_BLOCK, VECTOR_STAGING,
    Shape, ceil_div, groups,
)


RESULT_CAPACITY = 2 * 1024**2
CORES = (32, 128, 342, 512)
BACKING_COSTS = (1, 4, 8, 16, 32, 64)
RHS_SETUP_COSTS = (0, 1)
DMA_PROFILES = ("single", "rhs_double", "rolling_lhs", "double")


def staging_width(span, profile):
    lhs_extra = {"single": 0, "rhs_double": 0, "rolling_lhs": 1, "double": span}
    return span + lhs_extra[profile], 1 if profile == "single" else 2


@dataclass(frozen=True)
class Plan:
    order: str
    rows: int
    span: int
    pinned_panels: int
    rhs_stage: str
    argument_bytes: int
    result_bytes: int
    backing_bytes: int
    feedback_bytes: int
    rhs_program_bytes: int


def subtiles(total, width, context):
    full, tail = divmod(total, width)
    return full * ceil_div(width, context) + ceil_div(tail, context)


def cohort_plans(shape, context, profile, *, result_capacity=RESULT_CAPACITY,
                 stored_word=FP32_WORD, traffic_word=FP32_WORD):
    """Row-cohort plans cover full K and the intermediate K-span choices."""
    span_count = shape.k_blocks
    panels = shape.panels
    rhs_panel = span_count * RHS_BLOCK
    common = shape.lhs + shape.output
    max_pinned = min(panels, ARGUMENT_CAPACITY // rhs_panel)
    for span in range(1, span_count + 1):
        lhs_width, rhs_buffers = staging_width(span, profile)
        complete = span == span_count
        spill_bytes = 0 if complete else (
            2 * (ceil_div(span_count, span) - 1) * shape.rows * panels * traffic_word
        )
        for pin in range(max_pinned + 1):
            # Unpinned weights can be redelivered per near-core row subgroup,
            # or retained in SRAM for all subgroups of the surrounding cohort.
            rhs_stages = ("resident",) if pin == panels else (
                ("span",) if span == 1 else ("block", "span")
            )
            for stage in rhs_stages:
                stage_blocks = {"resident": 0, "block": 1, "span": span}[stage]
                fixed_args = pin * rhs_panel + rhs_buffers * stage_blocks * RHS_BLOCK
                lhs_per_row = lhs_width * BANK_WORD
                rows_cap = min(shape.rows, (ARGUMENT_CAPACITY - fixed_args) // lhs_per_row)
                for rows in range(1, rows_cap + 1):
                    if complete:
                        scratch = min(rows, context) * FP32_WORD
                        result_bytes = rows * (panels - 1) * BANK_WORD + scratch
                    else:
                        result_bytes = rows * panels * max(BANK_WORD, stored_word)
                    result_bytes += VECTOR_STAGING
                    if result_bytes > result_capacity:
                        break
                    chunks = subtiles(shape.rows, rows, context)
                    cohorts = ceil_div(shape.rows, rows)
                    singleton = span_count if span == 1 else int(span_count % span == 1)
                    programmed_blocks = (span_count - singleton) * chunks + singleton * cohorts
                    if stage == "block":
                        loaded_blocks = programmed_blocks
                    else:
                        loaded_blocks = span_count * cohorts
                    rhs = pin * rhs_panel + (panels - pin) * loaded_blocks * RHS_BLOCK
                    program_bytes = panels * programmed_blocks * RHS_BLOCK
                    yield Plan(
                        "complete" if complete else "cohort", rows, span, pin, stage,
                        fixed_args + lhs_per_row * rows, result_bytes, common + rhs,
                        spill_bytes, program_bytes,
                    )


def panel_control(shape, context, profile):
    """Whole-K weight stationarity with full rows assembled from backing."""
    rhs_panel = shape.k_blocks * RHS_BLOCK
    lhs_width, _ = staging_width(shape.k_blocks, profile)
    for panel_group in range(1, shape.panels + 1):
        fixed_args = panel_group * rhs_panel
        lhs_per_row = lhs_width * BANK_WORD
        max_rows = min(context, shape.rows, (ARGUMENT_CAPACITY - fixed_args) // lhs_per_row)
        if max_rows <= 0:
            break
        chunks = ceil_div(shape.rows, max_rows)
        lhs_bytes = ceil_div(shape.panels, panel_group) * shape.lhs
        yield Plan(
            "panel_backing", max_rows, shape.k_blocks, panel_group, "resident",
            fixed_args + max_rows * lhs_per_row, max_rows * FP32_WORD + VECTOR_STAGING,
            lhs_bytes + shape.rhs + 3 * shape.output, 0,
            chunks * shape.panels * rhs_panel,
        )


def audit_feedback(shape, context, plan, *, traffic_word=FP32_WORD):
    """Enumerate K ranges, all flush/reload events and RHS programming moments."""
    spans = groups(shape.k_blocks, plan.span)
    words_written = 0
    words_read = 0
    loaded_blocks = 0
    for first, last in groups(shape.rows, plan.rows):
        row_count = last - first
        for start_k, stop_k in spans:
            for _ in range(shape.panels):
                for a, b in groups(row_count, context):
                    if start_k:
                        words_read += b - a
                    if stop_k < shape.k_blocks:
                        words_written += b - a
                    if stop_k - start_k > 1 or a == 0:
                        loaded_blocks += stop_k - start_k
    if words_written != words_read:
        raise ValueError("unbalanced feedback")
    if (words_written + words_read) * traffic_word != plan.feedback_bytes:
        raise ValueError("incorrect feedback accounting")
    if loaded_blocks * RHS_BLOCK != plan.rhs_program_bytes:
        raise ValueError("incorrect context-programming accounting")


def rank(plan, backing, setup):
    service = (backing * plan.backing_bytes, plan.feedback_bytes,
               setup * plan.rhs_program_bytes)
    return (sum(service), max(service), plan.result_bytes, plan.argument_bytes,
            plan.rhs_program_bytes, plan.rows)


def search(shape, context, profile):
    best = {}
    overlap = {}
    counts = {}
    for plan in chain(panel_control(shape, context, profile),
                      cohort_plans(shape, context, profile)):
        counts[plan.order] = counts.get(plan.order, 0) + 1
        for backing in BACKING_COSTS:
            for setup in RHS_SETUP_COSTS:
                key = (backing, setup, plan.order)
                score = rank(plan, backing, setup)
                if key not in best or score < best[key][0]:
                    best[key] = score, plan
                ideal = (score[1], score[0], *score[2:])
                if key not in overlap or ideal < overlap[key][0]:
                    overlap[key] = ideal, plan
    for plan in {item[1] for item in chain(best.values(), overlap.values())}:
        audit_feedback(shape, context, plan)
    results = [dict(backing_cost=backing, rhs_setup_cost=setup,
                    serial_service=score[0], ideal_overlap_lower_bound=score[1],
                    order_minimum_ideal_overlap=overlap[backing, setup, order][0][0],
                    **asdict(plan))
               for (backing, setup, order), (score, plan) in sorted(best.items())]
    return dict(shape=asdict(shape), core_vectors=context, dma_profile=profile,
                plans_examined=counts, best=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = args.parent.read_bytes()
    source = json.loads(payload)
    results = {
        label: [search(Shape(**raw["shape"]), core, profile)
                for core in CORES for profile in DMA_PROFILES]
        for label, raw in source["results"].items()
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "result.json").write_text(json.dumps(
        dict(status="complete", parent_sha256=sha256(payload).hexdigest(),
             source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
             argument_capacity=ARGUMENT_CAPACITY, result_capacity=RESULT_CAPACITY,
             results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
