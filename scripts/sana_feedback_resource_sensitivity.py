"""Separate persistent feedback capacity from its bandwidth on a SANA projection."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path

from residual_k_service_calendar import CONTEXT_ROWS, GEOMETRIES, PRIORITIES, Calendar, Projection, run
from residual_k_span_feedback import (
    RESULT_CAPACITY, Plan, audit_feedback, cohort_plans, panel_control,
)
from residual_layer_placement import BANK_WORD, FP32_WORD, VECTOR_STAGING, Shape, ceil_div


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-20-residual-k-span-feedback/result.json"
TIMED = ROOT / "reports/statistics/2026-12-20-residual-k-service-calendar/result.json"
CAPACITIES = (RESULT_CAPACITY, 3 * RESULT_CAPACITY // 4)
MODES = {
    "raw": (FP32_WORD, FP32_WORD, 0),
    "storage": (BANK_WORD, FP32_WORD, 0),
    "transport": (FP32_WORD, BANK_WORD, 0),
    "both_ideal": (BANK_WORD, BANK_WORD, 0),
    "both_paid": (BANK_WORD, BANK_WORD, 1),
}
FEEDBACK = ("fp32_read", "fp32_write")


class FeedbackCalendar(Calendar):
    """Price the persisted transfer and optional local conversion separately."""

    def __init__(self, dma, result, rhs, traffic_word, conversion):
        super().__init__(dma, result, rhs)
        self.traffic_word = traffic_word
        self.conversion = conversion

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        if kind in FEEDBACK:
            assert resource == "result" and amount % FP32_WORD == 0 and ticks is None
            words = amount // FP32_WORD
            amount = words * self.traffic_word
            ticks = ceil_div(amount, self.rates["result"]) + words * self.conversion
        return super().add(resource, amount, kind, *dependencies, ticks=ticks)


def evaluate_ledger(shape, plan, rates, traffic_word, conversion):
    dma, result, rhs = rates
    matrix = shape.rows * shape.panels * shape.k_blocks + ceil_div(plan.rhs_program_bytes, rhs)
    persisted = ceil_div(plan.feedback_bytes, result) + plan.feedback_bytes // traffic_word * conversion
    common_result = ceil_div(2 * shape.output, result) if plan.order != "panel_backing" else 0
    return (ceil_div(plan.backing_bytes, dma), matrix, persisted + common_result,
            2 * shape.rows * shape.panels)


def signatures(plan):
    return plan.rows, plan.span, plan.pinned_panels, plan.rhs_stage


def rescale(plan, storage_from, storage_to, traffic_from, traffic_to):
    if plan.order != "cohort":
        return plan
    state = (plan.result_bytes - VECTOR_STAGING) * storage_to // storage_from
    return replace(plan, result_bytes=state + VECTOR_STAGING,
                   feedback_bytes=plan.feedback_bytes * traffic_to // traffic_from)


def select(shape, cap, rates, stored, traffic, conversion, archive):
    def rank(plan):
        work = evaluate_ledger(shape, plan, rates, traffic, conversion)
        return sum(work), max(work), plan.result_bytes, plan.argument_bytes, signatures(plan)

    def floor_rank(plan):
        row = rank(plan)
        return row[1], row[0], *row[2:]

    serial = {}
    floors = {}
    examined = {}
    profile = "rolling_lhs"
    plans = chain(panel_control(shape, CONTEXT_ROWS, profile),
                  cohort_plans(shape, CONTEXT_ROWS, profile, result_capacity=cap,
                               stored_word=stored, traffic_word=traffic))
    for plan in plans:
        assert plan.result_bytes <= cap
        key = plan.order
        examined[key] = examined.get(key, 0) + 1
        if key not in serial or rank(plan) < rank(serial[key]):
            serial[key] = plan
        if key not in floors or floor_rank(plan) < floor_rank(floors[key]):
            floors[key] = plan
    selected = set(serial.values()) | set(floors.values())
    for plan in archive:
        plan = rescale(plan, FP32_WORD, stored, FP32_WORD, traffic)
        if plan.result_bytes <= cap:
            selected.add(plan)
    for plan in selected:
        audit_feedback(shape, CONTEXT_ROWS, plan, traffic_word=traffic)
    return (sorted(selected, key=lambda p: (p.order, signatures(p))),
            {k: floor_rank(p)[0] for k, p in floors.items()}, examined)


def realized(shape, plan, rates, traffic, conversion):
    cal = FeedbackCalendar(*rates, traffic, conversion)
    projection = Projection(shape, asdict(plan), cal, reuse_singleton=True)
    projection.build()
    reads = cal.bytes["row_read"] if plan.order == "panel_backing" else 0
    stores = cal.bytes["output_store"] if plan.order == "panel_backing" else 0
    dma = cal.bytes["lhs"] + cal.bytes["rhs"] + cal.bytes["skip"] + reads + stores
    assert (dma, sum(cal.bytes[k] for k in FEEDBACK), cal.bytes["rhs_program"]) == (
        plan.backing_bytes, plan.feedback_bytes, plan.rhs_program_bytes,
    )
    assert cal.bytes["issue"] == shape.rows * shape.panels * shape.k_blocks * BANK_WORD
    schedules = [cal.simulate(p) for p in PRIORITIES]
    return schedules


def exact_spill_layout(shape, candidate, capacity):
    """Reserve a local prefix and route its exact FP32 overflow through DMA."""
    limit = (capacity - VECTOR_STAGING - FP32_WORD) // FP32_WORD
    vectors = candidate.rows * shape.panels
    if vectors <= limit or vectors * BANK_WORD + VECTOR_STAGING + FP32_WORD > capacity:
        return None
    full, tail = divmod(shape.rows, candidate.rows)
    overflow = full * (vectors - limit) + max(0, tail * shape.panels - limit)
    boundaries = ceil_div(shape.k_blocks, candidate.span) - 1
    spill = 2 * overflow * boundaries * FP32_WORD
    total = candidate.feedback_bytes
    reservation = max(limit * FP32_WORD, vectors * BANK_WORD) + VECTOR_STAGING + FP32_WORD
    assert spill <= total and reservation <= capacity
    plan = replace(candidate, result_bytes=reservation, backing_bytes=candidate.backing_bytes + spill,
                   feedback_bytes=total - spill)
    return plan, limit, spill


class SpillCalendar(Calendar):
    external_words = 0

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        add = super().add
        if kind in FEEDBACK and self.external_words:
            assert amount >= self.external_words * FP32_WORD and ticks is None
            external = add("dma", self.external_words * FP32_WORD, kind + "_global", *dependencies)
            local = add(resource, amount - self.external_words * FP32_WORD, kind, *dependencies)
            return self.join(external, local)
        return add(resource, amount, kind, *dependencies, ticks=ticks)


def spilled_words(shape, tile, limit, panel, first, last):
    base = first // tile * tile
    rows = min(tile, shape.rows - base)
    offset = panel * rows + (first - base)
    local = max(0, min(last - first, limit - offset))
    return last - first - local


class SpillProjection(Projection):
    def __init__(self, shape, plan, calendar, limit):
        super().__init__(shape, plan, calendar, reuse_singleton=True)
        self.limit = limit

    def chunk(self, panel, first, last, start_k, stop_k, lhs, backing, rhs_load, *, reuse_weights=False):
        self.cal.external_words = spilled_words(self.shape, self.plan["rows"], self.limit,
                                                panel, first, last)
        return super().chunk(panel, first, last, start_k, stop_k, lhs, backing, rhs_load,
                             reuse_weights=reuse_weights)


def spill_control(shape, capacity, rates, logical):
    candidates = []
    floor = None
    serial = None
    by_cohorts = {}
    count = 0
    for half in cohort_plans(shape, CONTEXT_ROWS, "rolling_lhs", result_capacity=capacity,
                             stored_word=BANK_WORD):
        if half.order != "cohort":
            continue
        raw = rescale(half, BANK_WORD, FP32_WORD, FP32_WORD, FP32_WORD)
        info = exact_spill_layout(shape, raw, capacity)
        if info is None:
            continue
        plan, _, _ = info
        work = evaluate_ledger(shape, plan, rates, FP32_WORD, 0)
        count += 1
        score = sum(work), max(work), plan.result_bytes, signatures(plan)
        lower = max(work), sum(work), plan.result_bytes, signatures(plan)
        if serial is None or score < serial[0]:
            serial = score, raw
        if floor is None or lower < floor[0]:
            floor = lower, raw
        bucket = ceil_div(shape.rows, plan.rows)
        if bucket not in by_cohorts or score < by_cohorts[bucket][0]:
            by_cohorts[bucket] = score, raw
    assert floor is not None
    selected = logical | {serial[1], floor[1]} | {p for _, p in by_cohorts.values()}
    for raw in sorted(selected, key=lambda p: (p.order, signatures(p))):
        if raw.order != "cohort":
            continue
        info = exact_spill_layout(shape, raw, capacity)
        if info is None:
            continue
        plan, limit, spill = info
        cal = SpillCalendar(*rates)
        SpillProjection(shape, asdict(plan), cal, limit).build()
        assert sum(cal.bytes[k + "_global"] for k in FEEDBACK) == spill
        assert sum(cal.bytes[k] for k in FEEDBACK) == plan.feedback_bytes
        assert cal.bytes["lhs"] + cal.bytes["rhs"] + cal.bytes["skip"] + spill == plan.backing_bytes
        assert cal.bytes["rhs_program"] == plan.rhs_program_bytes
        assert cal.bytes["issue"] == shape.rows * shape.panels * shape.k_blocks * BANK_WORD
        schedules = [cal.simulate(p) for p in PRIORITIES]
        lower = max(evaluate_ledger(shape, plan, rates, FP32_WORD, 0))
        assert all(row["finish"] >= lower for row in schedules)
        candidates.append(dict(**asdict(plan), local_limit=limit, spill_bytes=spill,
                               floor=lower, schedules=schedules))
    best = min(candidates, key=lambda row: min(s["finish"] for s in row["schedules"]))
    previous = None
    below = best["rows"] - 1
    for plan in cohort_plans(shape, CONTEXT_ROWS, "rolling_lhs", result_capacity=capacity):
        if (plan.rows, plan.span, plan.pinned_panels, plan.rhs_stage) == (
            below, best["span"], best["pinned_panels"], best["rhs_stage"],
        ):
            previous = dict(**asdict(plan), schedules=realized(shape, plan, rates, FP32_WORD, 0))
            break
    return dict(candidates=candidates, best=best, same_order_one_row_smaller=previous,
                floor=floor[0][0], examined=count)


def comparison(shape, frozen, key, rates):
    cached = {}
    outcomes = []
    for capacity in CAPACITIES:
        cases = {}
        # Re-evaluate the union of candidate layouts in every legal format.
        selections = {}
        for mode, (stored, traffic, conversion) in MODES.items():
            selections[mode] = select(shape, capacity, rates, stored, traffic, conversion, frozen)
        logical = set()
        for mode, (stored, traffic, _) in MODES.items():
            for candidate in selections[mode][0]:
                logical.add(rescale(candidate, stored, FP32_WORD, traffic, FP32_WORD))
        for mode, (stored, traffic, conversion) in MODES.items():
            _, floors, examined = selections[mode]
            candidates = []
            for plan in sorted(logical, key=lambda p: (p.order, signatures(p))):
                plan = rescale(plan, FP32_WORD, stored, FP32_WORD, traffic)
                if plan.result_bytes > capacity:
                    continue
                cache_key = (plan.order, signatures(plan), traffic, conversion)
                if cache_key not in cached:
                    cached[cache_key] = realized(shape, plan, rates, traffic, conversion)
                schedules = cached[cache_key]
                lower = max(evaluate_ledger(shape, plan, rates, traffic, conversion))
                assert all(row["finish"] >= lower for row in schedules)
                candidates.append(dict(**asdict(plan), floor=lower, schedules=schedules))
            winners = {}
            for row in candidates:
                best = min(row["schedules"], key=lambda s: (s["finish"], s["policy"]))
                candidate = {**{k: v for k, v in row.items() if k != "schedules"}, **best}
                order = candidate["order"]
                if order not in winners or candidate["finish"] < winners[order]["finish"]:
                    winners[order] = candidate
            assert set(winners) == set(floors)
            cases[mode] = dict(best=winners, floors=floors, examined=examined, candidates=candidates)
            print(key, capacity, mode, {k: (v["rows"], v["span"], v["finish"])
                                       for k, v in winners.items()}, flush=True)
        exact_spill = spill_control(shape, capacity, rates, logical)
        print(key, capacity, "exact_spill", exact_spill["best"]["rows"], exact_spill["best"]["span"],
              min(s["finish"] for s in exact_spill["best"]["schedules"]), exact_spill["floor"], flush=True)
        outcomes.append(dict(capacity=capacity, modes=cases, exact_spill=exact_spill))
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = PARENT.read_bytes()
    archived = json.loads(TIMED.read_bytes())
    assert archived["parent_sha256"] == sha256(prior).hexdigest()
    scanned = json.loads(prior)
    control = next(row for row in scanned["results"]["sana"]
                   if row["core_vectors"] == CONTEXT_ROWS and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    frozen = [Plan(**{name: row[name] for name in Plan.__dataclass_fields__}) for row in archived["plans"]]
    result = []
    for key, dma, result_rate, rhs in GEOMETRIES:
        rates = dma, result_rate, rhs
        replay = [run(shape, plan, *rates) for plan in archived["plans"]]
        expected = next(row["comparison"] for row in archived["results"] if row["ports"] == key)
        assert replay == expected
        result.append(dict(profile=key, rates=rates, capacities=comparison(shape, frozen, key, rates)))
    data = dict(status="complete", timed_sha256=sha256(TIMED.read_bytes()).hexdigest(),
                shape=asdict(shape), results=result)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2) + chr(10))


if __name__ == "__main__":
    main()
