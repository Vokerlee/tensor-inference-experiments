"""Price first-K-block readiness and matched static DMA retiming in SANA."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from check_transfer_insertion_windows import RecordSchedules
from residual_k_service_calendar import Shape
from sana_cohort_qkv_release import (
    ARCHIVE, CAPACITY, PARENT, RATES, ChainedCalendar, ChainedProjection, actor,
    make_fit, phased_tail, realize_fit, starters,
)
from sana_ordered_consumer import REPORTS


COHORT = REPORTS / "2026-12-20-sana-cohort-qkv-release/result.json"
ROUTES = {
    "bulk": {},
    "chunk_barrier": {"rhs_chunk": 32768},
    "chunk_barrier_lhs": {"rhs_chunk": 32768, "lhs_first": True},
    "prefix": {"rhs_chunk": 32768, "progressive": True},
    "prefix_lhs": {"rhs_chunk": 32768, "progressive": True, "lhs_first": True},
    "prefix_reserved": {"rhs_chunk": 32768, "progressive": True, "lhs_first": True,
                        "protect_first": True},
    "subblock_reserved": {"rhs_chunk": 4096, "progressive": True, "lhs_first": True,
                          "protect_first": True},
}
GROUP_LIMITS = {"group_one": 1, "group_two": 2, "group_three": 3,
                "group_one_lhs": 1, "group_three_lhs": 3}


class QKVTrace(RecordSchedules, ChainedCalendar):
    def __init__(self, quota, route):
        super().__init__(quota, False)
        self.qkv_route = route
        self.qkv_entries = []


def summarize_entries(cal, policy):
    starts, ends = cal.traces[policy]
    parents = [task[3] for task in cal.tasks]
    result = []
    for entry in cal.qkv_entries:
        setup = entry["program"]
        boundary = ends[entry["boundary"]]
        rhs = entry["rhs"]
        lhs = entry["external"]
        local = entry["local"]
        window = set()
        queue = list(parents[setup])
        while queue:
            candidate = queue.pop()
            if ends[candidate] > boundary and candidate not in window:
                window.add(candidate)
                queue.extend(parents[candidate])
        live_dma = [i for i, t in enumerate(cal.tasks)
                    if t[0] == "dma" and starts[i] < boundary < ends[i]]
        assert len(live_dma) <= 1
        pending = [i for i in window if cal.tasks[i][0] == "dma" and ends[i] > boundary]
        critical_dma = sum(ends[i] - max(boundary, starts[i]) for i in pending)
        # Admission sees which earlier descriptors have retired. Count
        # only an in-flight command's remaining service and charge full
        # service for each earlier or required descriptor still queued.
        older = {i for i in range(entry["group_start"]) if ends[i] > boundary}
        closure = older | {i for i in window if ends[i] > boundary}
        remaining = {
            i: ends[i] - boundary if starts[i] < boundary else cal.tasks[i][1]
            for i in closure
        }
        closed_service = sum(remaining.values())
        older_service = sum(remaining[i] for i in older)
        first_operand_ready = max(ends[rhs], ends[lhs] if lhs is not None else boundary,
                                  ends[local] if local is not None else boundary)
        first_read = starts[setup]
        assert first_read >= first_operand_ready >= boundary
        if entry["protected"]:
            for i, t in enumerate(cal.tasks):
                if t[1] and starts[i] < first_read and ends[i] > boundary:
                    assert i in closure, (i, t, entry)
            assert first_read - boundary <= closed_service
        result.append(dict(boundary=boundary, planned_rhs=rhs, lhs=lhs, local=local,
                           issued=first_read, dma_required=critical_dma,
                           upper_service=closed_service if entry["protected"] else None,
                           older_service=older_service,
                           in_flight=[(cal.tasks[i][2], ends[i] - boundary) for i in live_dma],
                           operands_ready=first_operand_ready, extra_wait=first_read - first_operand_ready))
    return result


def compare_case(shape, raw, original, tail, route):
    label = original["label"]
    quota = original["quota"]
    fit = make_fit(shape, raw, quota, False)
    assert fit is not None
    limit = GROUP_LIMITS.get(route)
    protocol = ROUTES.get(route)
    if protocol is None:
        protocol = {"rhs_chunk": 32768, "lhs_first": True} if route.endswith("_lhs") else {}
    cal = QKVTrace(quota, protocol)
    record = realize_fit(shape, fit, label, False, quota, bool(original["retained"]),
                         bool(original["early_group"]), tail, cal, ChainedProjection,
                         recycle=original["recycle"], group_limit=limit)
    if limit is None:
        assert record["traffic"] == original["traffic"]
    else:
        reuse_reads = {"qkv_lhs", "retained_norm_load"}
        assert all(record["traffic"].get(k, 0) == original["traffic"].get(k, 0)
                   for k in set(record["traffic"]) | set(original["traffic"]) if k not in reuse_reads)
    assert record["result_bytes"] == original["result_bytes"]
    assert record["unique_retained"] == original["unique_retained"]
    if route == "bulk":
        assert record["best"]["completions_sha256"] == original["best"]["completions_sha256"]
    return dict(case=(label, quota, original["early_group"], original["retained"], original["recycle"]),
                route=route, best=record["best"], candidates=record["schedules"],
                traffic={key: record["traffic"].get(key, 0)
                         for key in ("qkv_rhs", "qkv_lhs", "retained_norm_load", "qkv_issue")},
                entries=summarize_entries(cal, record["best"]["policy"]))


def evaluate(case_selection, family):
    parent = COHORT.read_bytes()
    archived = json.loads(parent)
    raw = json.loads(ARCHIVE.read_bytes())
    native = json.loads(PARENT.read_bytes())
    assert archived["archive_sha256"] == sha256(ARCHIVE.read_bytes()).hexdigest()
    assert archived["receiver_sha256"] == sha256(PARENT.read_bytes()).hexdigest()
    shape = Shape(**raw["shape"])
    narrow = next(r for r in raw["results"] if r["profile"] == "narrow")
    capacity = next(r for r in narrow["capacities"] if r["capacity"] == CAPACITY)
    recipes = {name: plan for name, plan, approximated in starters(shape, capacity) if not approximated}
    tail = phased_tail(shape, native["geometry"], dict(zip(
        ("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES, strict=True)))
    original = [row for row in archived["cases"] if not row["narrow"] and
                bool(row["early_group"]) == (case_selection == "early")]
    cases = []
    for index, row in enumerate(original):
        modes = ROUTES if family == "prefix" else GROUP_LIMITS
        options = [compare_case(shape, recipes[row["label"]], row, tail, route) for route in modes]
        cases.extend(options)
        if index % 8 == 0:
            print(index, options[0]["case"],
                  [(r["route"], r["best"]["first_qkv_tile"], r["best"]["qk_export"]) for r in options],
                  flush=True)
    return dict(parent_sha256=sha256(parent).hexdigest(), phase=case_selection, family=family, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("early", "phased"), required=True)
    parser.add_argument("--family", choices=("prefix", "group"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.phase, args.family), separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
