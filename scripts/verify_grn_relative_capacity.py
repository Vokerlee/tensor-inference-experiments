"""Check the frozen task-relative capacity screen at a native GRN/FC2 barrier."""

import argparse
from hashlib import sha256
from pathlib import Path
import json
from math import ceil

from audit_grn_retention_service import HEAD, HEAD_BYTES, K, TAIL_BYTES
from compare_grn_common_arena import ArenaReplay
from graph_deadline_screen import LiveValue, Task, anchor_memory, screen


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-19-grn-common-arena/results.json"


def model(rows, profile, ordered):
    """Relax ingress, preserving the all-input reciprocal and raw lifetimes."""
    gap, issue, lanes, roots = profile
    raw_bytes = HEAD_BYTES + TAIL_BYTES
    tail = (2 * rows - 1) * gap
    head = (rows - 1) * gap + ceil(HEAD / roots)
    reciprocal = max(0, head - tail) + ceil(16 / roots) + ceil((K - HEAD) / roots) + 1
    norm = ceil(K / lanes)
    multiply = 3 * issue
    tasks = [Task("input-cut", "ingress", tail), Task("reciprocal", "scalar", reciprocal, ("input-cut",)),
             Task("reserve-normalized", "vector", 0, ("reciprocal",)),
             Task("normalize", "vector", norm, ("reserve-normalized",))]
    tasks += [Task("first-latch", "matrix", 0, ("normalize",)),
              Task("matrix", "matrix", multiply, ("first-latch",))]
    # A latch retires the relevant raw values at issue rather than
    # at completion. Retiring the whole tail at its earliest first
    # legal issue relaxes the real sequence of per-row releases.
    prior = "matrix" if ordered else "reciprocal"
    tail_ticks = (rows - 1) * (norm + multiply) if ordered else multiply
    tasks += [Task("tail-latch", "pipeline", 0, (prior,)),
              Task("remaining", "pipeline", tail_ticks, ("tail-latch",)),
              Task("return", "link", 4, ("matrix", "remaining"))]
    values = (LiveValue("input-cut", ("first-latch",), raw_bytes),
              LiveValue("input-cut", ("tail-latch",), (rows - 1) * raw_bytes),
              LiveValue("reserve-normalized", ("matrix",), raw_bytes))
    return tasks, values


def native(rows, profile, capacity):
    # The raw route never inspects compact record sizes or codes. The
    # upstream archive supplies the count, profile and actual BF16 geometry.
    records = [(HEAD_BYTES, "raw-bf16")] * rows
    return ArenaReplay(records, "raw", capacity, *profile, "reuse",
                       arena=capacity, guarded=True).run()


def effects(tasks, values, incumbent, capacities, profile):
    at = anchor_memory(tasks, values)
    relative = max(at.values())
    offsets = (0, 1, 3 * profile[1], 64, 256)
    checks = []
    for slack in offsets:
        deadline = incumbent + slack
        for capacity in capacities:
            raw = screen(tasks, values, capacity, deadline)
            reasons = raw["reject"]
            absolute = raw["peak"]
            assert "chain" not in reasons and "port" not in reasons
            checks.append(dict(capacity=capacity, deadline=deadline, slack=slack,
                               absolute=absolute, baseline_reject=bool(reasons),
                               relative_reject=relative > capacity,
                               baseline_reasons=reasons))
    return {"anchored": at, "maximum": relative, "checks": checks}


def run():
    content = PARENT.read_bytes()
    archived = json.loads(content)
    rows, = {item["rows"] for item in archived["metadata"].values()}
    raw_bytes = HEAD_BYTES + TAIL_BYTES
    assert raw_bytes == 2 * K and rows > 1
    live = rows * raw_bytes
    cap = live + raw_bytes
    outputs = []
    for profile in sorted({tuple(case["profile"]) for case in archived["cases"]}):
        matched = [case for case in archived["cases"] if tuple(case["profile"]) == profile]
        assert all(case["raw"] is None for case in matched if case["capacity"] == 40 * 1024)
        references = [case["raw"]["finish"] for case in matched if case["capacity"] == 48 * 1024]
        incumbent, = set(references)
        assert cap == 48 * 1024
        capacities = (40 * 1024, live - 1, live, cap - 1, cap)
        traces = {c: native(rows, profile, c) for c in capacities}
        assert traces[cap]["finish"] == incumbent and traces[cap]["arena_peak"] == cap
        assert all(traces[c]["finish"] is None for c in capacities[:-1])
        ordered = effects(*model(rows, profile, True), incumbent, capacities, profile)
        unordered = effects(*model(rows, profile, False), incumbent, capacities, profile)
        assert ordered["maximum"] == cap and unordered["maximum"] == live
        for outcome in (ordered, unordered):
            for row in outcome["checks"]:
                finish = traces[row["capacity"]]["finish"]
                feasible = finish is not None and finish <= row["deadline"]
                assert not feasible or not (row["baseline_reject"] or row["relative_reject"])
        excluded = [row for row in ordered["checks"]
                    if row["relative_reject"] and not row["baseline_reject"]]
        assert excluded
        outputs.append(dict(profile=profile, reference=incumbent, ordered=ordered, unordered=unordered,
                            additionally_excluded=excluded, native=traces))
    return dict(predecessor_sha256=sha256(content).hexdigest(), rows=rows, raw_bytes=raw_bytes, profiles=outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
