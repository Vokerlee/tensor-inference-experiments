"""Audit whether the first retained consumer can release its source at capture."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from gradient_result_port import TracedCalendar
from gradient_spill_transport import RoutedCalendar
from gradient_streamed_landing import ARENA, RAW_BYTES, ROOT, exact_source, independent_source, make_calendar, prepare


REPORTS = ROOT / "reports/statistics"
PRIOR = REPORTS / "2026-12-20-gradient-result-port/result.json"
STREAMED = REPORTS / "2026-12-20-gradient-streamed-landing/result.json"
HANDOFFS = ("issued", "captured", "relayed-issued", "relayed")
MODES = ("packed", "dma", "result")


def live_peak(events):
    live = peak = 0
    for _, delta in sorted(events):
        live += delta
        assert live >= 0
        peak = max(peak, live)
    assert live == 0
    return peak


class LeaseAudit:
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        by_kind = {}
        for i, (_, _, name, _) in enumerate(self.tasks):
            by_kind.setdefault(name, []).append(i)
        slots = by_kind["fc2_argument"]
        released = by_kind.get("fc2_argument_release", [])
        issues = by_kind["fc2_issue"]
        assert len(slots) == len(issues)
        self.forward_last = max(finished[i] for i in by_kind["fc2_result"])
        self.forward_first = min(finished[i] for i in by_kind["fc2_result"])
        self.first_issue = finished[issues[0]]
        self.first_argument = finished[slots[0]]
        self.issue_gap = max(finished[consumer] - finished[arg] for arg, consumer in zip(slots, issues, strict=True))
        self.peak_lhs = 0
        if released:
            assert len(slots) == len(released)
            events = [(tick, delta) for a, b in zip(slots, released, strict=True)
                      for tick, delta in ((started[a], 1), (finished[b], -1))]
            self.peak_lhs = live_peak(events)
            assert self.peak_lhs <= self.lhs_limit
        reads = by_kind.get("retention_capture_read", [])
        writes = by_kind.get("retention_capture_store", [])
        fanout = by_kind.get("retention_fanout_release", [])
        if fanout:
            assert not reads and len(writes) == len(fanout)
            sources = [next(dep for dep in self.tasks[write][3] if self.tasks[dep][2] == "fc2_argument")
                       for write in writes]
            assert all(finished[arg] <= started[write] for arg, write in zip(sources, writes, strict=True))
            latch = by_kind.get("retention_latch_release", fanout)
            assert len(latch) == len(fanout)
            assert all(finished[older] <= started[newer] for older, newer in zip(latch, sources[1:]))
            assert all(finished[older] <= started[newer] for older, newer in zip(fanout, writes[1:]))
        else:
            assert len(reads) == len(writes)
        if reads:
            assert all(finished[read] <= started[write] for read, write in zip(reads, writes, strict=True))
            assert all(finished[older] <= started[newer] for older, newer in zip(writes, reads[1:]))
        self.relay_pairs = len(reads)
        self.fanout_pairs = len(fanout)

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        extra = dict(fanout_pairs=self.fanout_pairs) if self.fanout_pairs else {}
        return dict(**result, **extra, forward_first=self.forward_first, forward_finish=self.forward_last,
                    first_issue=self.first_issue, first_capture=self.first_argument,
                    worst_capture_to_issue=self.issue_gap, peak_lhs_slots=self.peak_lhs,
                    relay_pairs=self.relay_pairs)


class Measured(LeaseAudit, TracedCalendar):
    pass


class MeasuredResult(LeaseAudit, RoutedCalendar):
    pass


def profile(source, prepared, cases, rate, dma, lhs_limit, mode, handoff):
    rows = []
    for old in cases:
        target = "dma" if old["packed"] else old["spill_port"]
        candidate_mode = "packed" if old["packed"] else target
        if mode != candidate_mode:
            continue

        def calendar(backing, result, rhs):
            if mode == "result":
                cal = MeasuredResult(backing, result, rhs, ("local", "local"), 16, 2, share_result=True)
            else:
                cal = Measured(backing, result, rhs)
            cal.lhs_limit = lhs_limit
            return cal

        case = make_calendar(source, prepared, old["traversal"], dma, old["packed"], old["slots"],
                             old["placement"], result_rate=rate, spill_port=target,
                             calendar_type=calendar, lhs_slots=lhs_limit, handoff=handoff)
        assert case["peak"] == old["peak"] <= ARENA
        assert case["peak_lhs_slots"] <= lhs_limit
        for key in ("fc2_argument", "fc2_issue", "fc2_program", "partial_read", "partial_write",
                    "fc2_result", "gradient_operand_stage", "gradient_issue", "gradient_return"):
            assert case["bytes"].get(key, 0) == old["bytes"].get(key, 0)
        if handoff.startswith("relayed"):
            pairs = len(prepared[0]) if mode == "packed" else old["spill_count"]
            assert pairs == case["relay_pairs"]
            assert case["bytes"].get("retention_capture_read", 0) == pairs * RAW_BYTES
            assert case["bytes"].get("retention_capture_store", 0) == pairs * RAW_BYTES
        else:
            assert case["relay_pairs"] == 0
            if handoff.startswith("fanned"):
                pairs = len(prepared[0]) if mode == "packed" else old["spill_count"]
                assert pairs == case.get("fanout_pairs", 0)
                assert case["bytes"].get("retention_capture_read", 0) == 0
                assert case["bytes"].get("retention_capture_store", 0) == pairs * RAW_BYTES
        rows.append(case)
    best = min(rows, key=lambda row: (row["finish"], row["forward_finish"], row["peak"]))
    return dict(mode=mode, handoff=handoff, rows=rows, best=best)


def calibrate(source, prepared, cases, rate):
    for old in cases:
        candidate = make_calendar(source, prepared, old["traversal"], old["backing_rate"], old["packed"],
                                  old["slots"], old["placement"], result_rate=rate,
                                  spill_port=old["spill_port"], calendar_type=TracedCalendar)
        assert all(candidate[key] == old[key] for key in ("finish", "peak", "completions_sha256"))


def run():
    data = PRIOR.read_bytes()
    old = json.loads(data)
    lineage = json.loads(STREAMED.read_bytes())
    primary, capture = exact_source([lineage["cohorts"][0]["offset"]])
    independent, transfer = independent_source()
    assert capture == old["capture"] and transfer == old["transfer"]
    studies = []
    for name, source in (("primary", primary[0]), ("independent", independent)):
        prepared = prepare(source)
        for rate in (32, 256):
            control = next(row["candidates"] for row in old[name] if row["result_rate"] == rate)
            calibrate(source, prepared, control, rate)
            for dma, limit in product((4, 8), (1, 2)):
                rows = [profile(source, prepared, control, rate, dma, limit, mode, handoff)
                        for mode, handoff in product(MODES, HANDOFFS)]
                minima = {handoff: min((row for row in rows if row["handoff"] == handoff),
                                       key=lambda row: row["best"]["finish"])["best"]["finish"]
                          for handoff in HANDOFFS}
                print(name, rate, dma, limit, minima, flush=True)
                studies.append(dict(cohort=name, result_rate=rate, dma=dma, lhs_slots=limit,
                                    cases=rows, minima=minima))
    return dict(prior_sha256=sha256(data).hexdigest(), capture=capture, transfer=transfer, studies=studies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
