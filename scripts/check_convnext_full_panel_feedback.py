"""Price fixed feedback formats on the complete archived ConvNeXt panel."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import CONTEXT_ROWS, PRIORITIES, Calendar, Projection
from residual_k_span_feedback import cohort_plans
from residual_layer_placement import BANK_WORD, FP32_WORD, RHS_BLOCK, VECTOR_STAGING, Shape, ceil_div


ROOT = Path("reports/statistics/2026-12-04-full-row-accumulator/results")
EVIDENCE = ROOT / "full-row-state-20261204/report.json.gz"
AUDIT = ROOT / "full-row-state-audit-20261204/report.json.gz"
CAPACITIES = (112 * 1024, 128 * 1024, 2**18, 2**21)
TILES = (128, 256, 512, 768, 1024, 1536, 2048)
RATES = (32, 256)


@dataclass(frozen=True)
class Format:
    name: str
    word: int
    codec_ticks: int

    def bytes(self, rows):
        if self.name == "int24":
            assert rows % 4 == 0
            return ceil_div(rows * (384 + 4), BANK_WORD) * BANK_WORD
        return rows * self.word


FORMATS = (Format("fp32", FP32_WORD, 0), Format("int24", 388, 0),
           Format("int24", 388, 1), Format("fp16", BANK_WORD, 0), Format("fp16", BANK_WORD, 1))


class PanelProjection(Projection):
    def __init__(self, shape, plan, cal, format):
        super().__init__(shape, plan, cal, reuse_singleton=True)
        self.format = format

    def chunk(self, panel, first, last, start_k, stop_k, lhs, backing, rhs_load, *, reuse_weights=False):
        assert panel == 0 and not backing
        rows = last - first
        amount = self.format.bytes(rows)
        cost = self.format.codec_ticks * rows
        if start_k:
            saved = self.feedback.pop((panel, first))
            read = self.cal.add("result", amount, "fp32_read", saved, self.core)
            self.core = self.cal.add("vector", 0, "decode_feedback", read, ticks=cost)
        issue_end, programmed = self.issue_chunk(rows, start_k, stop_k, lhs, rhs_load,
                                                  reuse_weights=reuse_weights)
        if stop_k < self.shape.k_blocks:
            converted = self.cal.add("vector", 0, "encode_feedback", issue_end, ticks=cost)
            self.core = self.cal.add("result", amount, "fp32_write", converted, self.last_drain)
            self.feedback[panel, first] = self.core
        else:
            returned = self.cal.add("result", rows * FP32_WORD, "final_fp32_return", issue_end,
                                    self.last_drain, self.staging_slot[0])
            epilogue = self.cal.add("vector", 0, "fp32_bias", returned, ticks=rows)
            export = self.cal.add("dma", rows * FP32_WORD, "output_store", epilogue)
            ready = self.cal.add("vector", 0, "row_ready", export, ticks=0)
            for row in range(first, last):
                self.retired_rows[row] = ready
            self.staging_slot[0] = export
            self.core = returned
        return issue_end, programmed


def evidence():
    packed = EVIDENCE.read_bytes()
    report = json.loads(gzip.decompress(packed))
    audit = json.loads(gzip.decompress(AUDIT.read_bytes()))
    assert audit["status"] == "complete"
    assert audit["evidence_sha256"] == sha256(gzip.decompress(packed)).hexdigest()
    assert audit["capture_sha256"] == report["capture_report_sha256"]
    assert report["matrix_shape"] == [9216, 768, 128]
    assert report["groups"] == 3 and report["nonterminal_int24_cohorts"] == 4608
    assert report["nonterminal_raw_cohorts"] == 0
    assert report["metrics"]["codec"]["against_reference"]["identical"]
    accounting = {}
    for fmt in FORMATS:
        logical = (384 + 4) if fmt.name == "int24" else fmt.word
        bytes_key = {"int24": "actual_feedback_bytes_control16", "fp32": "baseline_feedback_bytes",
                     "fp16": "fp16_or_bf16_data_bytes"}[fmt.name]
        assert report["feedback"][bytes_key] == 2 * 2 * report["matrix_shape"][0] * logical
        accounting[fmt.name] = report["feedback"][bytes_key]
    return report, {
        "report_sha256": sha256(packed).hexdigest(),
        "audit_sha256": sha256(AUDIT.read_bytes()).hexdigest(),
        "audit_status": audit["status"],
        "arithmetic_arrays_sha256": report["arrays_sha256"],
        "logical_feedback": accounting,
        "fp16_errors": report["metrics"]["fp16"]["against_reference"],
    }


def plan_menu(shape):
    # Shape uses one virtual K128 transport block per W8A8 K256 step.
    # Both carry 256 bytes per row and program the same 32 KiB RHS extent.
    for plan in cohort_plans(shape, CONTEXT_ROWS, "rolling_lhs"):
        if plan.rows in TILES and plan.pinned_panels == 1 and plan.rhs_stage == "resident":
            yield plan


def run(shape, plan, rate, format):
    cal = Calendar(rate, BANK_WORD, BANK_WORD)
    projection = PanelProjection(shape, vars(plan), cal, format)
    projection.build()
    inventory = cal.bytes
    count = shape.rows // CONTEXT_ROWS
    transfers = 2 * (ceil_div(shape.k_blocks, plan.span) - 1) * count
    assert inventory["fp32_read"] + inventory["fp32_write"] == transfers * format.bytes(CONTEXT_ROWS)
    assert inventory["issue"] == shape.rows * shape.k_blocks * BANK_WORD
    assert inventory["rhs_program"] == plan.rhs_program_bytes
    assert inventory["lhs"] == shape.lhs and inventory["rhs"] == shape.rhs
    assert inventory["final_fp32_return"] == shape.rows * FP32_WORD
    assert inventory["output_store"] == 2 * shape.output
    assert inventory["rhs"] == 3 * RHS_BLOCK

    reservation = (plan.rows // CONTEXT_ROWS) * format.bytes(CONTEXT_ROWS) if transfers else 0
    codec_scratch = 2 * FP32_WORD if transfers and format.codec_ticks else 0
    output = CONTEXT_ROWS * FP32_WORD
    separate = reservation + output + VECTOR_STAGING + codec_scratch
    # In a one-context cohort the final reload retires every feedback word
    # before the output capture. The next feedback write waits for the
    # previous drain. These are dependencies of the unchanged calendar.
    aliased = max(reservation, output) + VECTOR_STAGING + codec_scratch if plan.rows == CONTEXT_ROWS else separate
    return dict(rows=plan.rows, span=plan.span, format=format.name, codec_ticks=format.codec_ticks,
                argument_bytes=plan.argument_bytes, result_bytes=aliased, separate_result_bytes=separate,
                bytes=dict(inventory), schedules=[cal.simulate(p) for p in PRIORITIES])


def summarize(candidates, capacity, first_deadline, layout):
    options = [
        dict(format=plan["format"], codec_ticks=plan["codec_ticks"], rows=plan["rows"],
             span=plan["span"], result_bytes=plan[layout], **row)
        for plan in candidates if plan[layout] <= capacity for row in plan["schedules"]
    ]
    baseline = [row for row in options if row["format"] == "fp32"]
    unconstrained = min(baseline, key=lambda row: row["finish"])
    groups = {}
    for key in ("fp32", "int24_free", "int24_paid", "fp16_free", "fp16_paid"):
        family = key.split("_")[0]
        ticks = int(key.endswith("_paid"))
        selected = [row for row in options if row["format"] == family and row["codec_ticks"] == ticks]
        # All codec families can also choose exact complete K with no conversion.
        selected += [row for row in baseline if row["span"] == 3]
        groups[key] = {
            "best": min(selected, key=lambda row: (row["finish"], row["first_full_row"])),
            "protected_best": min((row for row in selected
                                   if row["first_full_row"] <= unconstrained["first_full_row"]),
                                  key=lambda row: row["finish"], default=None),
            "strict_first_best": min((row for row in selected if row["first_full_row"] <= first_deadline),
                                     key=lambda row: row["finish"], default=None),
        }
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dma", type=int, choices=RATES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archived, source = evidence()
    rows, k, n = archived["matrix_shape"]
    shape = Shape(rows, k // 2, n)
    candidates = []
    for plan in plan_menu(shape):
        for format in FORMATS:
            if plan.span == shape.k_blocks and format.name != "fp32":
                continue
            candidates.append(run(shape, plan, args.dma, format))
    first_deadline = min(row["first_full_row"] for plan in candidates if plan["format"] == "fp32"
                         for row in plan["schedules"])
    cases = {layout: {capacity: summarize(candidates, capacity, first_deadline, layout)
                      for capacity in CAPACITIES}
             for layout in ("result_bytes", "separate_result_bytes")}
    result = dict(source=source, shape=archived["matrix_shape"], dma=args.dma, first_deadline=first_deadline,
                  cases=cases, candidates=candidates)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
