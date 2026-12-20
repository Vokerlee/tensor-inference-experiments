"""Price both FC2 backward readers of one late gradient on a single matrix."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from gradient_addressed_bridge import (
    CAPACITY, RELAY_ARGUMENT, ROOT, ROWS, PANEL, RAW_BYTES, AddressedBridge, Measured,
    exact_source, independent_source, make_calendar, prepare, ticks,
)
from residual_k_service_calendar import PRIORITIES
from residual_layer_placement import RHS_BLOCK


REPORTS = ROOT / "reports" / "statistics"
BRIDGE = REPORTS / "2026-12-20-gradient-addressed-bridge/result.json.gz"
STREAMED = REPORTS / "2026-12-20-gradient-streamed-landing/result.json"
ORDERS = ("input_first", "first_weight_then_input", "weight_first")
FP32 = 4
BF16 = 2


class BothReaders:
    def add(self, resource, amount, kind, *dependencies, ticks=None):
        job = super().add(resource, amount, kind, *dependencies, ticks=ticks)
        if kind in ("gradient_program", "gradient_reprogram", "gradient_issue"):
            self.exclusive_accesses[job] = ("argument",)
        return job

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        matrix_order = sorted((i for i,t in enumerate(self.tasks) if t[0] == "matrix"), key=started.__getitem__)
        programmed = None
        for i in matrix_order:
            kind = self.tasks[i][2]
            if kind in ("gradient_program", "gradient_reprogram"):
                programmed = kind
            elif kind == "input_gradient_contraction":
                programmed = kind
            elif kind == "gradient_issue":
                assert programmed in ("gradient_program", "gradient_reprogram")
        for job, (first, last) in self.input_grad_ranges.items():
            assert 0 <= first < last <= CAPACITY
            if self.tasks[job][2] == "input_gradient_return" and hasattr(self, "spill_base"):
                spill_end = self.spill_base + len(self.spills) * RAW_BYTES
                assert first >= spill_end
        dw = [finished[i] for i,t in enumerate(self.tasks) if t[2] == "gradient_return"]
        dx = [finished[i] for i,t in enumerate(self.tasks) if t[2] == "input_gradient_return"]
        assert len(dw) == len(dx) == self.input_grad_panels
        self.endpoints = dict(first_dW=min(dw), final_dW=max(dw), first_dX=min(dx), final_dX=max(dx),
                              whole_backward=max(*dw, *dx))

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        return dict(**result, **self.endpoints)


class AddressedBoth(BothReaders, AddressedBridge):
    pass


class MeasuredBoth(BothReaders, Measured):
    pass


def add_input_gradient(cal, ready, previous):
    panels = cal.input_grad_panels
    # Charge all work needed to derive the dense dX operand from the
    # already staged gradient. The first 48 rows are shared with dW.
    # No extra backed read of a different dY is introduced.
    dy = ROWS * PANEL * BF16
    copy = cal.add("argument", 2 * dy, "input_gradient_copy", ready)
    argument_start = RELAY_ARGUMENT + RAW_BYTES
    argument_total = 2 * RHS_BLOCK + dy
    assert argument_start + argument_total <= CAPACITY
    cal.input_grad_ranges[copy] = argument_start, argument_start + dy
    result_total = panels * ROWS * PANEL * FP32
    result_start = CAPACITY - result_total
    last_result = None
    for p in range(panels):
        # The original six FC2 RHS panels were resident in operand SRAM.
        # Read, transpose, and stage one of them into a disjoint range.
        read = cal.add("argument", RHS_BLOCK, "input_gradient_weight_read", previous if p else ready)
        t = cal.add("vector", 0, "transpose_input_weight", read, ticks=PANEL)
        staged = cal.add("argument", RHS_BLOCK, "input_gradient_weight_stage", t)
        cal.input_grad_ranges[staged] = argument_start + dy, argument_start + argument_total
        consumed = cal.add("matrix", dy, "input_gradient_contraction", staged, copy, previous,
                           ticks=ticks(RHS_BLOCK, cal.rates["matrix"]) + ROWS)
        cal.exclusive_accesses[consumed] = ("argument",)
        cal.bytes["input_gradient_program"] += RHS_BLOCK
        size = ROWS * PANEL * FP32
        last_result = cal.add("result", size, "input_gradient_return", consumed, last_result)
        cal.input_grad_ranges[last_result] = result_start + p * size, result_start + (p + 1) * size
        previous = consumed
    return previous


def run(cohort):
    bridge_bytes = BRIDGE.read_bytes()
    stream_bytes = STREAMED.read_bytes()
    archived = next(r for r in json.loads(gzip.decompress(bridge_bytes)) if r["cohort"] == cohort)
    if cohort == "primary":
        rows, evidence = exact_source([json.loads(stream_bytes)["cohorts"][0]["offset"]])
        source = rows[0]
    else:
        source, evidence = independent_source()
    prepared = prepare(source)
    panels = len(source[0]) // PANEL
    assert panels == 6 and len(source) == ROWS
    profiles = []
    for rate, link in ((256, 10), (256, 16), (32, 64)):
        old = next(r for r in archived["profiles"] if r["result_rate"] == rate and r["bridge"] == link)
        reference = {"result": old["best"], **old["controls"]}
        candidates = []
        for mode, anchor in reference.items():
            params = (source, prepared, anchor["traversal"], 4, mode == "packed",
                      anchor["slots"], anchor["placement"])
            handoff = anchor.get("handoff")
            if handoff is None:
                # Match the narrow successor from the argument-lease
                # archive, where the winner's handoff is the case key.
                path = REPORTS / "2026-12-20-gradient-argument-handoff/result.json.gz"
                lease = json.loads(gzip.decompress(path.read_bytes()))
                case = next(r for r in lease["studies"] if
                            (r["cohort"], r["result_rate"], r["dma"], r["lhs_slots"]) == (cohort, rate, 4, 2))
                handoff = next(r["handoff"] for r in case["cases"] if r["mode"] == mode and
                               r["best"]["completions_sha256"] == anchor["completions_sha256"])

            def factory(dma, result, rhs, extended=False):
                if mode == "result":
                    cls = AddressedBoth if extended else AddressedBridge
                    cal = cls(dma, result, rhs, link, panels, handoff, anchor["slots"])
                else:
                    cls = MeasuredBoth if extended else Measured
                    cal = cls(dma, result, rhs)
                    cal.lhs_limit = 2
                if extended:
                    cal.input_grad_panels = panels
                    cal.input_grad_ranges = {}
                return cal

            kw = dict(result_rate=rate, spill_port="result" if mode == "result" else "dma",
                      lhs_slots=2, handoff=handoff)
            calibrated = make_calendar(*params, **kw, calendar_type=factory, policies=(anchor["policy"],))
            assert all(calibrated[k] == anchor[k] for k in
                       ("finish", "first_full_row", "forward_finish", "peak", "completions_sha256"))
            for order in ORDERS:
                for policy in PRIORITIES:
                    row = make_calendar(*params, **kw, calendar_type=lambda *a: factory(*a, extended=True),
                                        second_gradient=add_input_gradient, second_gradient_order=order,
                                        policies=(policy,))
                    assert row["peak"] == anchor["peak"] <= 58_584
                    assert row["bytes"]["input_gradient_return"] == ROWS * panels * PANEL * FP32
                    assert row["bytes"]["input_gradient_program"] == panels * RHS_BLOCK
                    assert row["bytes"].get("gradient_reprogram", 0) == (
                        RHS_BLOCK if order == "first_weight_then_input" else 0)
                    assert row["endpoints"] if "endpoints" in row else row["finish"] == row["whole_backward"]
                    candidates.append(dict(mode=mode, order=order, **row))
        controls = [r for r in candidates if r["mode"] != "result"]
        incumbent = min(controls, key=lambda x: (x["finish"], x["first_dX"], x["first_dW"]))
        balanced = [r for r in candidates if all(r[k] <= incumbent[k] for k in ("first_dW", "first_dX", "forward_finish"))]
        output = dict(rate=rate, link=link, archived={k: v["finish"] for k, v in reference.items()},
                      incumbent=incumbent, best=min(balanced, key=lambda x: x["finish"]), candidates=candidates)
        print(cohort,rate,link,[(r["mode"], r["order"], r["finish"], r["first_dW"], r["first_dX"])
                                for r in (output["incumbent"],output["best"])], flush=True)
        profiles.append(output)
    return dict(cohort=cohort, evidence=evidence, bridge_sha256=sha256(bridge_bytes).hexdigest(),
                streamed_sha256=sha256(stream_bytes).hexdigest(), profiles=profiles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("primary", "independent"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.cohort), separators=(",", ":")) + "\n")
