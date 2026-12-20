"""Compare a compile-time exclusion rule with an independent finite scheduling control."""

import argparse
from collections import Counter
import json
from itertools import product
from pathlib import Path

from graph_deadline_screen import LiveValue, Task, anchor_memory, exact_schedule, screen


ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "reports/statistics"


def archive(name):
    return json.loads((STATS / name / "result.json").read_text())


def archived_controls():
    pv = next(r for r in archive("2026-12-20-attention-late-reader")["cases"] if r["case"] == 21)
    channels = [r for r in pv["cases"] if r["name"] in ("late_exact_default", "late_exact_unified")]
    # By tick 33 the full prefix has arrived. The fixture forbids the
    # last read before the two PV returns, without using their elapsed times.
    attention = [dict(capacity=r["cap"], forced=4 * pv["keys_per_row"],
                      reject=4 * pv["keys_per_row"] > r["cap"],
                      feasible=r["paid"]["fixed_wide"] is not None) for r in channels]

    convnext = archive("2026-12-20-gradient-result-port")["primary"]
    # Independent byte inventory of the K-major mapping: 120 partial
    # read/write pairs (1 KiB each), 24 results (1 KiB), six late results
    # (64 KiB), and 30 moved activation packets (512 B each) read and written.
    byte_count = 120 * 1024 * 2 + 24 * 1024 + 6 * 65536 + 30 * 512 * 2
    gradient = []
    for profile in convnext:
        rate = profile["result_rate"]
        target = profile["best"]["packed"]["finish"]
        measured = profile["best"]["result_raw"]["finish"]
        assert profile["best"]["result_raw"]["traversal"] == "K-major"
        lower = byte_count // rate
        assert profile["best"]["result_raw"]["service_by_resource"]["result"] == lower
        gradient.append(dict(rate=rate, window_deadline_from_incumbent=target,
                             port_floor=lower, excludes_strict_win=lower >= target,
                             actual_strict_win=measured < target))

    # First-frame compulsory inventory only. Corresponding portions of a
    # second frame have not arrived, so temporal Winograd cannot retire it.
    wan_record = next(row for row in archive("2026-12-20-wan-subframe-last-read")["results"]
                      if row["route"] == "winograd" and row["scenario"]["capacity"] == 12288
                      and row["scenario"]["separation"] == 128 and row["scenario"]["read"] == 128)
    feasible = next(row["feasible"] for row in wan_record["comparison"]
                    if row["split"] and row["feedback"] and not row["programs"])
    wan = dict(first_frame=3 * 1536, input_reservation=1024, capacity=12 * 1024,
               reject=3 * 1536 + 1024 > 12 * 1024, archived_split_feasible=feasible)
    return dict(attention=attention, gradient=gradient, wan_weak_bound=wan)


def fork_plan(packed, separate, observation):
    """Two forward readers and a modeled late exact consumer of the same words."""
    tasks = [
        Task("source", "ingress", 1),
        Task("rhs", "ingress", 2, release=1),
        Task("observe", "vector", 1, ("source",), release=observation),
        Task("multiply", "matrix", 2, ("source", "rhs", "observe")),
        Task("normalize", "vector", 2, ("multiply",)),
    ]
    values = [
        LiveValue("rhs", ("multiply",), 3),
        LiveValue("multiply", ("normalize",), 4),
    ]
    if packed:
        tasks += [
            Task("encode", "codec" if separate else "vector", 2, ("source",)),
            Task("decode", "codec" if separate else "vector", 2, ("normalize", "encode")),
            Task("late", "vector", 2, ("decode",)),
        ]
        values += [
            LiveValue("source", ("multiply", "encode"), 5),
            LiveValue("encode", ("decode",), 3),
            LiveValue("decode", ("late",), 5),
        ]
    else:
        tasks.append(Task("late", "vector", 2, ("normalize",)))
        values.append(LiveValue("source", ("multiply", "late"), 5))
    return tasks, values


def held_fork():
    cases = []
    for packed, separate, observation, capacity, deadline in product(
        (False, True), (False, True), (0, 6), (7, 9, 12), (8, 10, 12, 14)
    ):
        if separate and not packed:
            continue
        tasks, values = fork_plan(packed, separate, observation)
        prediction = screen(tasks, values, capacity, deadline)
        # Exact results never influence the prediction or the frozen menu.
        exact = exact_schedule(tasks, values, capacity, deadline)
        assert not prediction["reject"] or exact["witness"] is None
        anchors = anchor_memory(tasks, values)
        anchor_excludes = max(anchors.values()) > capacity
        assert not anchor_excludes or exact["witness"] is None
        cases.append(dict(packed=packed, separate=separate, observation=observation,
                          capacity=capacity, deadline=deadline, prediction=prediction, exact=exact,
                          anchored_bytes=anchors, anchor_excludes=anchor_excludes))
    counts = Counter()
    for case in cases:
        counts["cases"] += 1
        counts["excluded"] += bool(case["prediction"]["reject"])
        counts["unresolved_impossible"] += not case["prediction"]["reject"] and case["exact"]["witness"] is None
        counts["feasible"] += case["exact"]["witness"] is not None
        counts["unresolved_impossible_after_anchor"] += (
            not case["prediction"]["reject"] and not case["anchor_excludes"] and case["exact"]["witness"] is None
        )
    return dict(counts=dict(counts), cases=cases)


def replacement_control():
    tasks = (
        Task("source", "ingress", 1),
        Task("replace", "vector", 1, ("source",)),
        Task("read", "matrix", 1, ("replace",)),
    )
    values = (LiveValue("source", ("replace",), 5), LiveValue("replace", ("read",), 5))
    anchors = anchor_memory(tasks, values)
    exact = exact_schedule(tasks, values, 5, 3)
    assert max(anchors.values()) == 5 and exact["witness"][:2] == (3, 5)
    return dict(anchors=anchors, exact=exact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    saved = dict(status="complete", controls=archived_controls(), held=held_fork(), replacement=replacement_control())
    print(json.dumps(saved["held"]["counts"]))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(saved, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
