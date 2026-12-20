"""Check whether half-beat feedback pays on the captured 96-lane FC2 geometry."""

import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path

from check_convnext_full_panel_feedback import PanelProjection
from residual_k_service_calendar import CONTEXT_ROWS, PRIORITIES, Calendar
from residual_k_span_feedback import cohort_plans
from residual_layer_placement import BANK_WORD, FP32_WORD, VECTOR_STAGING, Shape, ceil_div, groups


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports/statistics/2026-12-20-feedback-exact-lanes/result-grn.json"
SHAPE = Shape(3136, 384, 96)
CAPACITIES = (112 * 1024, 128 * 1024)
COHORTS = (128, 256, 512, 768, 1024, 1536, 2048)


class Format:
    def __init__(self, name, stored, codec_ticks, *, paired=True, free_transport=False):
        self.name = name
        self.stored = stored
        self.codec_ticks = codec_ticks
        self.paired = paired
        self.free_transport = free_transport

    def space(self, rows):
        return ceil_div(self.stored * rows, BANK_WORD) * BANK_WORD

    def bytes(self, rows):
        if self.free_transport:
            return 0
        return self.space(rows) if self.paired else rows * BANK_WORD


FORMATS = (Format("fp32", FP32_WORD, 0), Format("dense_fp32", 4 * SHAPE.n, 0),
           Format("fp16", BANK_WORD, 0), Format("dense_fp16", 2 * SHAPE.n, 0),
           Format("half_free", BANK_WORD // 2, 0), Format("half_paid", BANK_WORD // 2, 1),
           Format("half_no_pair", BANK_WORD // 2, 0, paired=False),
           Format("free_transport", BANK_WORD // 2, 0, free_transport=True))


def reproduce_quality():
    blob = EVIDENCE.read_bytes()
    archive = json.loads(blob)
    results = archive["evidence"]["results"]
    assert archive["cap"] == BANK_WORD // 2
    mode = "8-recenter"
    assert archive["mixed_bytes"]["96"][mode] == 127
    counts = {}
    for threshold in (128, 256):
        counts[threshold] = {name: sum(row["classifications"][str(threshold)]["passes"][name][1]
                                       for row in results) for name in (mode, "fp16")}
    assert counts[128][mode] == counts[128]["fp16"] == sum(row["lengths"][1] for row in results) == 96
    return dict(sha256=sha256(blob).hexdigest(), sample=96, mask=mode, thresholds=counts)


def replay(plan, rate, format):
    cal = Calendar(rate, BANK_WORD, BANK_WORD)
    projection = PanelProjection(SHAPE, vars(plan), cal, format)
    projection.build()
    physical_cohorts = tuple(tuple(d - c for c, d in groups(b - a, CONTEXT_ROWS))
                             for a, b in groups(SHAPE.rows, plan.rows))
    saves = ceil_div(SHAPE.k_blocks, plan.span) - 1
    inventory = cal.bytes
    check = saves * sum(format.bytes(rows) for chunks in physical_cohorts for rows in chunks)
    assert inventory["fp32_write"] == inventory["fp32_read"] == check
    assert inventory["rhs_program"] == plan.rhs_program_bytes
    assert inventory["issue"] == SHAPE.rows * SHAPE.k_blocks * BANK_WORD
    assert inventory["lhs"] == SHAPE.lhs and inventory["rhs"] == SHAPE.rhs
    assert inventory["final_fp32_return"] == SHAPE.rows * FP32_WORD
    assert inventory["output_store"] == 2 * SHAPE.output
    buffers = []
    for chunks in physical_cohorts:
        output = max(chunks) * FP32_WORD
        feedback = sum(format.space(rows) for rows in chunks) if saves else 0
        scratch = FP32_WORD * 2 if saves and format.codec_ticks else 0
        storage = max(output, feedback) if len(chunks) == 1 else output + feedback
        buffers.append(storage + scratch + VECTOR_STAGING)
    return dict(format=format.name, span=plan.span, cohort=plan.rows,
                result_bytes=max(buffers), traffic=2 * check,
                schedules=[cal.simulate(p) for p in PRIORITIES])


def best(entries, names, capacity, deadline=None):
    options = (dict(format=row["format"], span=row["span"], cohort=row["cohort"],
                    result_bytes=row["result_bytes"], traffic=row["traffic"], **schedule)
               for row in entries if row["format"] in names and row["result_bytes"] <= capacity
               for schedule in row["schedules"] if deadline is None or schedule["first_full_row"] <= deadline)
    return min(options, key=lambda x: (x["finish"], x["first_full_row"], x["result_bytes"]), default=None)


def run():
    quality = reproduce_quality()
    plan_rows = [p for p in cohort_plans(SHAPE, CONTEXT_ROWS, "rolling_lhs") if p.rows in COHORTS
                 and p.pinned_panels == 1 and p.rhs_stage == "resident"]
    work = []
    exact = {"fp32", "dense_fp32"}
    static = exact | {"fp16", "dense_fp16"}
    for rate in (32, 256):
        entries = [replay(plan, rate, fmt) for plan, fmt in itertools.product(plan_rows, FORMATS)
                   if plan.span < SHAPE.k_blocks or fmt.name == "fp32"]
        deadline = min(s["first_full_row"] for r in entries if r["format"] in exact for s in r["schedules"])
        references = {}
        for capacity in CAPACITIES:
            references[capacity] = {"deadline": deadline}
            for names, label in ((exact, "exact"), (static, "strong_static"),
                                 (static | {"half_free"}, "half_free"),
                                 (static | {"half_paid"}, "half_paid"),
                                 (static | {"half_no_pair"}, "half_no_pair"),
                                 (static | {"free_transport"}, "free_transport")):
                references[capacity][label] = dict(final_only=best(entries, names, capacity),
                                                  protected=best(entries, names, capacity, deadline))
        work.append(dict(dma=rate, alternatives=entries, references=references))
    return dict(shape=vars(SHAPE), quality=quality, records=work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":"), sort_keys=True) + "\n")
