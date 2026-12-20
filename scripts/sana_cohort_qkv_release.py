"""Retest the SANA cohort boundary through an actual downstream QKV task graph."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Shape
from residual_k_span_feedback import Plan
from residual_layer_placement import (
    ARGUMENT_CAPACITY, BANK_WORD, FP32_WORD, RHS_BLOCK, VECTOR_STAGING, groups,
)
from sana_feedback_resource_sensitivity import FEEDBACK, SpillCalendar, exact_spill_layout, spilled_words
from sana_native_receiver import NativeBridge, phased_tail
from sana_ordered_consumer import ConsumerCalendar, REPORTS
from sana_retained_qkv import PARENT, TILE, RetainingBridge, projection_reservation, qkv_calendar


ARCHIVE = REPORTS / "2026-12-20-sana-feedback-resource-sensitivity" / "result.json"
CAPACITY = 3 * 2**19
RATES = (32, 256, 256)
QUOTAS = (2, 16)
FIRST_TILE_DEADLINES = (650_000, 800_000, 900_000, 1_100_000, 1_300_000)


class ChainedCalendar(ConsumerCalendar, SpillCalendar):
    def __init__(self, quota, narrow):
        super().__init__(*RATES, quota)
        self.narrow = narrow
        self.tiles = {}
        self.first_norm = None

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        if self.narrow and kind in FEEDBACK:
            assert amount % FP32_WORD == 0 and ticks is None and not self.external_words
            vectors = amount // FP32_WORD
            amount = vectors * BANK_WORD
            ticks = vectors * (BANK_WORD // RATES[1] + 1)
        return super().add(resource, amount, kind, *dependencies, ticks=ticks)

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        return dict(**result, first_qkv_tile=self.first_tile_tick, first_norm=self.first_norm_tick,
                    bridge_peak_slots=self.peak_slots)

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        self.first_tile_tick = finished[self.tiles[0]]
        self.first_norm_tick = finished[self.first_norm]
        assert self.first_norm_tick <= self.first_tile_tick <= max(finished)


class ChainedProjection(RetainingBridge):
    def __init__(self, shape, plan, cal, local_rows, spill_limit, early_group):
        super().__init__(shape, plan, cal, 0)
        self.local_rows = local_rows
        self.reuse_singleton = True
        self.spill_limit = spill_limit
        self.early_group = early_group

    def normalize(self, ready):
        if len(self.prepared) not in self.local_rows:
            return NativeBridge.normalize(self, ready)
        norm = self.cal.add("vector", 0, "layernorm_and_modulation", ready, ticks=self.norm_ticks)
        return self.cal.add("result", self.row_bytes, "retained_norm_store", norm)

    def load_tile(self, first, last, ready):
        cached = sum(row in self.local_rows for row in range(first, last))
        local = self.cal.add("result", cached * self.row_bytes, "retained_norm_load", ready) if cached else None
        external = self.cal.add("dma", (last - first - cached) * self.row_bytes, "qkv_lhs", ready) if last - first > cached else None
        return local, external

    def chunk(self, panel, first, last, start_k, stop_k, lhs, backing, rhs_load, *, reuse_weights=False):
        self.cal.external_words = 0 if self.spill_limit is None else spilled_words(
            self.shape, self.plan["rows"], self.spill_limit, panel, first, last,
        )
        return super().chunk(panel, first, last, start_k, stop_k, lhs, backing, rhs_load,
                             reuse_weights=reuse_weights)

    def retire_cohort(self, first, last):
        if first != 0 or self.early_group == 0:
            return super().retire_cohort(first, last)
        assert not self.feedback and not self.done and TILE <= last < self.shape.rows
        before = self.cal.join(*range(len(self.cal.tasks)))
        self.cal.tiles.update(qkv_calendar(self.cal, self.shape, self.retained, before,
                                           TILE, self.early_group, input_loader=self.load_tile,
                                           row_stop=TILE, track_tiles=True, **getattr(self.cal, "qkv_route", {})))
        boundary = self.cal.join(*range(len(self.cal.tasks)))
        self.core = self.lhs_body = boundary
        self.lhs_head[:] = [boundary, boundary]
        self.rhs_stage[:] = [boundary, boundary]
        self.staging_slot[:] = [boundary, boundary]
        return boundary


def actor(row):
    return Plan(**{name: row[name] for name in Plan.__dataclass_fields__})


def starters(shape, capacity_profile):
    raw = capacity_profile["modes"]["raw"]["best"]
    paid = capacity_profile["modes"]["both_paid"]["best"]["cohort"]
    exact = capacity_profile["exact_spill"]
    selected = [(k, actor(v), False) for k, v in raw.items()]
    selected.append(("paid_512", actor(paid), True))
    baseline = actor(exact["best"])
    def full_feedback(plan, spill):
        result = plan.rows * shape.panels * FP32_WORD + VECTOR_STAGING
        return replace(plan, result_bytes=result, backing_bytes=plan.backing_bytes - spill,
                       feedback_bytes=plan.feedback_bytes + spill)

    selected.append(("exact_342", full_feedback(baseline, exact["best"]["spill_bytes"]), False))
    below = exact["same_order_one_row_smaller"]
    assert below is not None and below["rows"] == 341 and baseline.rows == 342
    selected.append(("exact_341", actor(below), False))
    wide_512 = full_feedback(actor(paid), 0)
    selected.append(("exact_512", replace(wide_512, feedback_bytes=paid["feedback_bytes"] * 2), False))
    return selected


def make_fit(shape, raw, quota, narrow):
    room = CAPACITY - quota * shape.panels * BANK_WORD
    if raw.result_bytes <= room:
        return raw, None, 0
    assert raw.order == "cohort" and not narrow
    return exact_spill_layout(shape, raw, room)


def checks(cal, shape, plan, local_rows, panel_group, early_group, spill):
    b = cal.bytes
    n = shape.panels
    first = TILE if early_group else 0
    rest = shape.rows - first
    groups_seen = ceil_groups(3 * n, panel_group)
    early_seen = ceil_groups(3 * n, early_group) if early_group else 0
    retained = len(local_rows)
    early_kept = sum(row < first for row in local_rows)
    local = early_seen * early_kept + groups_seen * (retained - early_kept)
    external = early_seen * (first - early_kept) + groups_seen * (rest - retained + early_kept)
    row_bytes = n * BANK_WORD
    assert b["bridge_raw_store"] == (0 if plan.order == "panel_backing" else shape.output)
    assert b["bridge_norm_store"] == (shape.rows - retained) * row_bytes
    assert b["retained_norm_store"] == retained * row_bytes
    assert b["retained_norm_load"] == local * row_bytes
    assert b["qkv_lhs"] == external * row_bytes
    assert b["qkv_rhs"] == (1 + bool(early_group)) * 3 * n**2 * RHS_BLOCK
    assert b["qkv_program"] == len(groups(shape.rows, TILE)) * 3 * n**2 * RHS_BLOCK
    assert b["qkv_issue"] == shape.rows * 3 * n**2 * BANK_WORD
    assert b["qkv_return"] == 2 * b["qkv_store"] == 6 * shape.output
    assert b["issue"] == shape.rows * n * shape.k_blocks * BANK_WORD
    assert b["rhs_program"] == plan.rhs_program_bytes
    assert sum(b[k] for k in FEEDBACK) == plan.feedback_bytes
    assert sum(b[k + "_global"] for k in FEEDBACK) == spill
    backing_output = 2 * shape.output if plan.order == "panel_backing" else 0
    assert b["lhs"] + b["rhs"] + b["skip"] + spill + backing_output == plan.backing_bytes


def ceil_groups(total, width):
    return (total + width - 1) // width


def replay(shape, raw, label, narrow, quota, retain, early, tail, *, recycle=False):
    fit = make_fit(shape, raw, quota, narrow)
    if fit is None:
        return None
    return realize_fit(shape, fit, label, narrow, quota, retain, early, tail,
                       ChainedCalendar(quota, narrow), ChainedProjection, recycle=recycle)


def realize_fit(shape, fit, label, narrow, quota, retain, early, tail, cal, projector, *,
                recycle=False, capacity=CAPACITY, group_limit=None, policies=PRIORITIES):
    plan, limit, spill = fit
    group = tail["panel_group"] if group_limit is None else min(tail["panel_group"], group_limit)
    arg, downstream = projection_reservation(TILE, group, shape.panels)
    assert arg <= ARGUMENT_CAPACITY
    row_size = shape.panels * BANK_WORD
    reserve = max(plan.result_bytes + quota * row_size, downstream)
    retained = min(shape.rows, (capacity - reserve) // row_size) if retain else 0
    assert reserve + retained * row_size <= capacity
    if early:
        pin = plan.pinned_panels * shape.k_blocks * RHS_BLOCK
        early_group = (ARGUMENT_CAPACITY - pin - TILE * row_size) // (shape.panels * RHS_BLOCK)
        if plan.order == "panel_backing" or early_group < 1:
            return None
        if group_limit is not None:
            early_group = min(early_group, group)
        assert early_group <= group
    else:
        early_group = 0

    local_rows = set(range(retained))
    if recycle:
        assert early and retain
        first_recycled = max(plan.rows, retained)
        recycled = min(TILE, retained, shape.rows - first_recycled)
        if not recycled:
            return None
        local_rows.update(range(first_recycled, first_recycled + recycled))
        assert sum(row < plan.rows for row in local_rows) <= retained
        assert sum(row >= TILE for row in local_rows) <= retained

    projection = projector(shape, asdict(plan), cal, local_rows, limit, early_group)
    projection.build()
    cal.first_norm = projection.prepared[0]
    phase = cal.join(*range(len(cal.tasks)))
    cal.tiles.update(qkv_calendar(cal, shape, retained, phase, TILE, group, input_loader=projection.load_tile,
                                  row_start=TILE if early else 0, track_tiles=True, **getattr(cal, "qkv_route", {})))
    checks(cal, shape, plan, local_rows, group, early_group, spill)
    suffix = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    cases = [cal.simulate(p) for p in policies]
    for row in cases:
        row["qk_export"] = row["finish"] + suffix
    best = min(cases, key=lambda row: (row["qk_export"], row["first_qkv_tile"]), default=None)
    return dict(label=label, narrow=narrow, plan=asdict(plan), quota=quota, retained=retained,
                result_bytes=reserve + retained * row_size, spill=spill, early_group=early_group,
                recycle=recycle, unique_retained=len(local_rows),
                best=best, schedules=cases, traffic=dict(cal.bytes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    resource = ARCHIVE.read_bytes()
    archived = json.loads(resource)
    native = PARENT.read_bytes()
    next_block = json.loads(native)
    original = next(row for row in archived["results"] if row["profile"] == "narrow")
    assert original["rates"] == list(RATES)
    cap = next(row for row in original["capacities"] if row["capacity"] == CAPACITY)
    shape = Shape(**archived["shape"])
    assert (shape.rows, shape.n) == (next_block["geometry"]["rows"], next_block["geometry"]["width"])
    tail = phased_tail(shape, next_block["geometry"],
                       dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))
    cases = []
    for label, raw, narrow in starters(shape, cap):
        for quota in QUOTAS:
            for retain in (False, True):
                for early in (False, True):
                    case = replay(shape, raw, label, narrow, quota, retain, early, tail)
                    if case is not None:
                        cases.append(case)
                    if retain and early:
                        recycled = replay(shape, raw, label, narrow, quota, retain, early, tail, recycle=True)
                        if recycled is not None:
                            cases.append(recycled)
        print(label, [(c["early_group"], c["best"]["first_qkv_tile"], c["best"]["qk_export"])
                      for c in cases if c["label"] == label], flush=True)
    winners = {}
    for family, options in (("exact", [c for c in cases if not c["narrow"]]), ("all", cases)):
        rows = [dict(**s, label=c["label"], quota=c["quota"], early_group=c["early_group"],
                     retained=c["retained"], spill=c["spill"], recycle=c["recycle"],
                     unique_retained=c["unique_retained"]) for c in options for s in c["schedules"]]
        deadlines = [dict(deadline=t, best=min((r for r in rows if r["first_qkv_tile"] <= t),
                                               key=lambda r: r["qk_export"], default=None))
                     for t in FIRST_TILE_DEADLINES]
        winners[family] = dict(first=min(rows, key=lambda r: r["first_qkv_tile"]),
                               finish=min(rows, key=lambda r: r["qk_export"]), deadlines=deadlines)
    output = dict(status="complete", archive_sha256=sha256(resource).hexdigest(),
                  receiver_sha256=sha256(native).hexdigest(), capacity=CAPACITY, rates=RATES,
                  receivers=next_block["geometry"], winners=winners, cases=cases)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + chr(10))


if __name__ == "__main__":
    main()
