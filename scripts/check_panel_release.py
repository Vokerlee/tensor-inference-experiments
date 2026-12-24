"""Independent event search and literal record replay for panel_release."""
import json
import re
from argparse import ArgumentParser
from collections import deque
from heapq import heappop, heappush
from itertools import product
from hashlib import sha256
from pathlib import Path

from panel_release import Machine, solve


def event_minimum(machine):
    """Lower competitor: any unit of prep credit may serve the next reader.

    The state records individual row depths (sorted by symmetry), free
    preparation credits, and the loaded panel. No saturated-run recurrence
    or assumption on when to idle is used.
    """
    n, k = machine.rows, machine.panels
    first = ((0,) * n, 0, 0)
    distance = {first: 0}
    work = [(0, first)]

    while work:
        time, state = heappop(work)
        if time != distance[state]:
            continue
        rows, credit, loaded = state
        if rows[0] == k:
            return time
        pending = sum(k - level for level in rows)
        partial = sum(0 < level < k for level in rows)
        occupied = pending - credit + machine.sum_slots * partial

        def admit(next_rows, next_credit, next_panel, delay):
            item = (next_rows, next_credit, next_panel)
            if time + delay < distance.get(item, float("inf")):
                distance[item] = time + delay
                heappush(work, (time + delay, item))

        if credit < min(machine.fifo, pending):
            admit(rows, credit + 1, loaded, 1)
        for panel in range(k):
            if panel != loaded:
                for made in range(min(machine.program, pending - credit,
                                      machine.fifo - credit) + 1):
                    admit(rows, credit + made, panel, machine.program)
        if loaded not in rows:
            continue
        levels = list(rows)
        levels[levels.index(loaded)] += 1
        delta = machine.sum_slots * ((loaded == 0) - (loaded == k - 1))
        for made in (0, 1):
            after = credit + made - 1
            if (0 <= after <= machine.fifo and made <= pending - credit
                    and occupied - made + delta <= machine.result_slots):
                admit(tuple(sorted(levels)), after, loaded, 1)
    return None


def replay(machine, plan):
    """Execute named records in an actual FIFO with no future buffer credits."""
    order = []
    next_row = [0] * machine.panels
    for run in plan.runs:
        assert run.count >= 0
        for _ in range(run.count):
            order.append((next_row[run.panel], run.panel))
            next_row[run.panel] += 1
    assert next_row == [machine.rows] * machine.panels
    assert order[0][1] == 0

    raw = set(order)
    opened = set()
    rows = [0] * machine.rows
    fifo = deque()
    issued = produced = frames = peak_fifo = 0
    peak_result = len(raw)
    loaded = 0

    def frame(update):
        nonlocal issued, produced, frames, peak_result, peak_fifo
        frames += 1
        if produced < len(order) and (len(fifo) < machine.fifo or update):
            item = order[produced]
            raw.remove(item)
            fifo.append(item)
            produced += 1
        if update:
            # Empty-queue forwarding and simultaneous pop/push cost one frame.
            row, panel = fifo.popleft()
            assert order[issued] == (row, panel)
            assert panel == loaded == rows[row]
            if panel == 0:
                opened.add(row)
            if panel == machine.panels - 1:
                opened.remove(row)
            rows[row] += 1
            issued += 1
        used = len(raw) + machine.sum_slots * len(opened)
        assert used <= machine.result_slots and len(fifo) <= machine.fifo
        peak_result = max(peak_result, used)
        peak_fifo = max(peak_fifo, len(fifo))

    for _ in range(plan.idle):
        frame(False)
    for index, run in enumerate(plan.runs):
        if index:
            for _ in range(machine.program):
                frame(False)
            loaded = run.panel
        for _ in range(run.count):
            frame(True)
    assert not raw and not opened and not fifo
    assert rows == [machine.panels] * machine.rows
    assert frames == plan.cost(machine)
    return {"frames": frames, "peak_result": peak_result, "peak_fifo": peak_fifo}


def check_small():
    solved = impossible = 0
    for n, k, width, fifo, price in product(range(1, 6), range(2, 5),
                                           (1, 2, 4), (0, 1, 3), (0, 1, 3)):
        for slack in range(n + 2):
            spec = Machine(n, k, width, n * k + slack, fifo, price)
            expected = event_minimum(spec)
            plan = solve(spec)
            actual = replay(spec, plan)["frames"] if plan else None
            if actual != expected:
                raise AssertionError((spec, plan, actual, expected))
            if plan is None:
                impossible += 1
            else:
                solved += 1
    return {"matched_feasible": solved, "matched_impossible": impossible}


def read_shapes():
    report = "reports/statistics/2026-12-22-grn-precision-crossover/README.md"
    content = (Path(__file__).resolve().parents[1] / report).read_bytes()
    source_digest = sha256(content).hexdigest()
    if source_digest != "76d61c13c94d83c7031dab64a67c2adf28307b9bae8ed1f7c41a8b7f0fcdc609":
        raise ValueError("review the pinned shape table before changing the digest")
    shapes = re.findall(r"^\| [0-3] \| (\d+) × (\d+) → (\d+) \|",
                        content.decode(), flags=re.MULTILINE)
    assert len(shapes) == 4
    return source_digest, [tuple(map(int, shape)) for shape in shapes]


def check_projection(shape):
    rows, inputs, outputs = shape
    assert inputs % 128 == 0 and outputs <= 128
    panels = inputs // 128
    results = []
    for banks, price in product(range(37, 50), (0, 128)):
        spec = Machine(rows, panels, 2, banks * 256, 512, price)
        plan = solve(spec)
        trace = replay(spec, plan)
        runs = plan.runs if price else plan.runs[:panels]
        results.append({
            "banks": banks,
            "program": price,
            "idle": plan.idle,
            "runs_zero_based": runs,
            "repetitions": 1 if price else rows,
            **trace,
        })
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest, shapes = read_shapes()
    report = {
        "source_sha256": digest,
        "shapes": shapes,
        "event_oracle": check_small(),
        "projection_stage_0": check_projection(shapes[0]),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["event_oracle"])
    for row in report["projection_stage_0"]:
        if row["program"]:
            print(row["banks"], row["frames"], row["idle"], len(row["runs_zero_based"]))


if __name__ == "__main__":
    main()
