"""Verify fixed-order transfer insertion on exact ConvNeXt and SDXL schedules."""

import argparse
from collections import defaultdict, deque
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from gradient_spill_transport import RoutedCalendar
from residual_k_service_calendar import Calendar
from gradient_streamed_landing import ROOT, exact_source, independent_source, make_calendar, prepare
from sdxl_shared_bridge_window import BridgeCalendar, FRONTIER
from sdxl_shortcut_layer_calendar import replay
from sdxl_shortcut_retention_frontier import TILE


GRADIENT = ROOT / "reports/statistics/2026-12-20-gradient-spill-transport/result.json"
STREAMED = ROOT / "reports/statistics/2026-12-20-gradient-streamed-landing/result.json"
SDXL = ROOT / "reports/statistics/2026-12-20-sdxl-shared-bridge-window/result.json.gz"
RADIUS = 3


class RecordSchedules:
    """Keep the original tasks, starts and finishes without changing arbitration."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.traces = {}

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        self.traces[policy] = self.stamps
        return result

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        self.stamps = (tuple(started), tuple(finished))


class GradientTrace(RecordSchedules, RoutedCalendar):
    pass


class ShortcutTrace(RecordSchedules, BridgeCalendar):
    pass


class OverlapTrace(RecordSchedules, Calendar):
    pass


def service_order(tasks, starts, exclusive=None):
    if exclusive is None:
        exclusive = {}
    lanes = defaultdict(list)
    for i, (lane, duration, _, _) in enumerate(tasks):
        if duration:
            for port in {lane, *exclusive.get(i, ())}:
                lanes[port].append(i)
    return {lane: sorted(ids, key=starts.__getitem__) for lane, ids in lanes.items()}


def build_graph(tasks, lanes, *, free=(), not_before=None):
    parents = [set(task[3]) for task in tasks]
    for lane in lanes.values():
        for left, right in zip(lane, lane[1:]):
            parents[right].add(left)
    kids = [[] for _ in tasks]
    for to, incoming in enumerate(parents):
        for source in incoming:
            kids[source].append(to)
    degree = list(map(len, parents))
    ready = deque(i for i, d in enumerate(degree) if d == 0)
    order = []
    end = [0] * len(tasks)
    if not_before is not None:
        for task, ready_tick in not_before.items():
            end[task] = ready_tick
    ticks = [0 if i in free else task[1] for i, task in enumerate(tasks)]
    while ready:
        i = ready.popleft()
        order.append(i)
        end[i] += ticks[i]
        for j in kids[i]:
            end[j] = max(end[j], end[i])
            degree[j] -= 1
            if degree[j] == 0:
                ready.append(j)
    if len(order) != len(tasks):
        return None
    tail = ticks.copy()
    for i in reversed(order):
        tail[i] += max((tail[j] for j in kids[i]), default=0)
    return dict(parents=parents, kids=kids, end=end, tail=tail, ticks=ticks, finish=max(end), order=order)


def reachable(children, node):
    remaining = list(children[node])
    seen = set()
    while remaining:
        i = remaining.pop()
        if i not in seen:
            seen.add(i)
            remaining.extend(children[i])
    return seen


def insertion_times(tasks, lanes, moving, gaps):
    """Predict all single-move completions from one graph build."""
    lane = tasks[moving][0]
    jobs = lanes[lane]
    assert moving not in jobs
    graph = build_graph(tasks, lanes)
    if graph is None:
        return {gap: None for gap in gaps}
    after = reachable(graph["kids"], moving)
    before = reachable(graph["parents"], moving)
    finish = graph["finish"]
    end = graph["end"]
    tail = graph["tail"]
    durations = graph["ticks"]
    result = {}
    for gap in gaps:
        pred = jobs[gap - 1] if gap else None
        succ = jobs[gap] if gap < len(jobs) else None
        if pred in after or succ in before:
            result[gap] = None
            continue
        choices = [finish]
        if pred is not None:
            choices.append(end[pred] + tail[moving])
        if succ is not None:
            choices.append(end[moving] + tail[succ])
        if pred is not None and succ is not None:
            choices.append(end[pred] + durations[moving] + tail[succ])
        result[gap] = max(choices)
    return result


def expanded_order(jobs, placement):
    result = []
    for gap in range(len(jobs) + 1):
        result.extend(placement.get(gap, ()))
        if gap < len(jobs):
            result.append(jobs[gap])
    return result


def neighborhood(place, size, other, *, first):
    # The pair crosses a genuine phase boundary. Keep windows disjoint
    # so the control never exchanges the older and later transfer.
    choices = range(max(0, place - RADIUS), min(size, place + RADIUS) + 1)
    return [p for p in choices if (p < other if first else p > other)] or [place]


def exact_pair(tasks, lanes, pair, gap_choices, baseline):
    lane = tasks[pair[0]][0]
    assert lane == tasks[pair[1]][0]
    jobs = [i for i in lanes[lane] if i not in pair]
    checked = {}
    for p in gap_choices[0]:
        for q in gap_choices[1]:
            if p >= q:
                continue
            order = expanded_order(jobs, {p: (pair[0],), q: (pair[1],)})
            graph = build_graph(tasks, dict(lanes, **{lane: order}))
            checked[p, q] = None if graph is None else graph["finish"]
    assert checked[baseline] == build_graph(tasks, lanes)["finish"]
    return checked


def sequential_pair(tasks, lanes, pair, choices, baseline, checked, indices):
    lane = tasks[pair[0]][0]
    jobs = [i for i in lanes[lane] if i not in pair]
    current = list(baseline)
    invalid = 0
    predictions = 0
    for i in indices:
        other = 1 - i
        anchor = current[other]
        anchored = expanded_order(jobs, {anchor: (pair[other],)})
        lookup = {p + int(p > anchor): p for p in choices[i] if
                  (p < anchor if i == 0 else p > anchor)}
        predicted = insertion_times(tasks, dict(lanes, **{lane: anchored}), pair[i], lookup)
        for moved, finish in predicted.items():
            trial = current.copy()
            trial[i] = lookup[moved]
            assert finish == checked[tuple(trial)]
            invalid += finish is None
            predictions += 1
        eligible = [gap for gap in predicted if predicted[gap] is not None]
        assert eligible
        best = min(eligible, key=lambda gap: (predicted[gap], abs(lookup[gap] - current[i]), gap))
        current[i] = lookup[best]
    return dict(gaps=current, finish=checked[tuple(current)], predictions=predictions, cycles=invalid)


def frozen_windows(tasks, lane_order, pair, ideal, checked):
    """Test insertion without shifting any other task's start."""
    jobs = [i for i in lane_order if i not in pair]
    end = ideal["end"]
    start = [end[i] - length for i, length in enumerate(ideal["ticks"])]
    successors = {i: [j for j, task in enumerate(tasks) if i in task[3]] for i in pair}
    free = 0
    for slots, optimum in checked.items():
        feasible = True
        arrivals = {}
        for i, gap in zip(pair, slots, strict=True):
            left = jobs[gap - 1] if gap else None
            right = jobs[gap] if gap < len(jobs) else None
            preds = [*tasks[i][3], *([left] if left is not None else [])]
            next_jobs = [*successors[i], *([right] if right is not None else [])]
            if any(j in pair and j not in arrivals for j in preds):
                feasible = False
                break
            earliest = max((arrivals[j] if j in arrivals else end[j] for j in preds), default=0)
            latest_end = min((start[j] for j in next_jobs if j not in pair), default=ideal["finish"])
            arrivals[i] = earliest + tasks[i][1]
            feasible &= arrivals[i] <= latest_end
        if feasible:
            assert optimum is not None and optimum <= ideal["finish"]
            free += 1
    return free


def test_pair(tasks, lanes, horizon, pair):
    lane = tasks[pair[0]][0]
    order = lanes[lane]
    first = order.index(pair[0])
    second = order.index(pair[1]) - 1
    assert second > first
    baseline = first, second
    size = len(order) - 2
    choices = (neighborhood(first, size, second, first=True),
               neighborhood(second, size, first, first=False))
    ideal_graph = build_graph(tasks, lanes, free=pair)
    ideal = ideal_graph["finish"]
    checked = exact_pair(tasks, lanes, pair, choices, baseline)
    best = min((n, pos) for pos, n in checked.items() if n is not None)
    a = sequential_pair(tasks, lanes, pair, choices, baseline, checked, (0, 1))
    b = sequential_pair(tasks, lanes, pair, choices, baseline, checked, (1, 0))
    return dict(pair=list(pair), names=[tasks[i][2] for i in pair], lane=lane,
                service=[tasks[i][1] for i in pair], original=horizon, free_fixed_order=ideal,
                best_exact=best[0], exact_gaps=list(best[1]), baseline_gaps=list(baseline),
                tested=len(checked), invalid=sum(n is None for n in checked.values()),
                keep_horizon=sum(n is not None and n <= horizon for n in checked.values()),
                keep_free_horizon=sum(n is not None and n <= ideal for n in checked.values()),
                frozen_free_horizon=frozen_windows(tasks, order, pair, ideal_graph, checked),
                store_first=a, load_first=b)


def inspect(cal, record, pairs):
    tasks = cal.tasks
    starts, finishes = cal.traces[record["policy"]]
    assert sha256(json.dumps(finishes, separators=(",", ":")).encode()).hexdigest() == record["completions_sha256"]
    lanes = service_order(tasks, starts)
    assert build_graph(tasks, lanes)["end"] == list(finishes)
    chosen = sorted({0, len(pairs) // 2, len(pairs) - 1})
    return [dict(packet=i, **test_pair(tasks, lanes, record["finish"], pairs[i])) for i in chosen]


def gradient_pairs(tasks):
    result = []
    for i, task in enumerate(tasks):
        if task[2] == "direct_load_transfer":
            reload, = task[3]
            spill, = (p for p in tasks[reload][3] if tasks[p][2] == "raw_spill")
            store, = (p for p in tasks[spill][3] if tasks[p][2] == "direct_store_transfer")
            result.append((store, i))
    return result


def gradient_cases():
    blob = GRADIENT.read_bytes()
    archived = json.loads(blob)
    offsets = json.loads(STREAMED.read_bytes())["cohorts"]
    inputs, ident = exact_source([offsets[0]["offset"]])
    independent, transfer = independent_source()
    cases = []
    for label, source, profiles, identity in (
        ("primary", inputs[0], archived["primary"], ident),
        ("independent", independent, archived["independent"], transfer),
    ):
        profile = next(p for p in profiles if (p["result_rate"], p["dma_rate"]) == (256, 4))
        previous = next(p for p in profile["best"] if p["route"] == "shared_result"
                        and p["bridge_rate"] == 16 and p["move_slots"] == 2)
        traces = []

        def factory(dma, result, rhs):
            cal = GradientTrace(dma, result, rhs, ("local", "local"), 16, 2, True)
            traces.append(cal)
            return cal

        row = make_calendar(source, prepare(source), previous["traversal"], 4, False,
                            previous["slots"], previous["placement"], result_rate=256,
                            spill_port="result", calendar_type=factory)
        assert row["completions_sha256"] == previous["completions_sha256"]
        assert row["peak"] == previous["peak"] and row["finish"] == previous["finish"]
        cal, = traces
        pairs = gradient_pairs(cal.tasks)
        assert len(pairs) == row["spill_count"]
        cases.append(dict(label=label, identity=identity, tested=inspect(cal, row, pairs),
                          original=previous["finish"], staging_bytes=1024))
    return dict(sha256=sha256(blob).hexdigest(), cases=cases)


def shortcut_cases():
    blob = gzip.decompress(SDXL.read_bytes())
    archived = json.loads(blob)
    cuts = {row["name"]: row for row in json.loads(FRONTIER.read_bytes())["cuts"]}
    cases = []
    for shape in archived["cases"]:
        # Condition on the existing high-retention witness from each cut.
        # The selections and the earliest/median/latest pair rule use no
        # outcome from the insertion search.
        previous = next(row for row in shape["cases"] if row["static_counts"] == [TILE, TILE, 0]
                        and row["order"] == "early_first" and not row["late_runs_first"]
                        and row["subdivide"] and not row["projected_deferred"])
        traces = []

        def factory(dma, result, rhs):
            cal = ShortcutTrace(dma, result, rhs, subdivide=True)
            traces.append(cal)
            return cal

        placement = dict(early=TILE, projected_resident=TILE, raw_resident=0)
        row = replay(cuts[shape["cut"]], 32, 0, previous["cap"], placement, "early_first",
                     False, calendar_type=factory)
        assert row["completions_sha256"] == previous["completions_sha256"]
        assert row["finish"] == previous["finish"]
        cal, = traces
        writes = [i for i, task in enumerate(cal.tasks) if task[2] == "bridge_retained_projected"]
        reads = [i for i, task in enumerate(cal.tasks) if task[2] == "bridge_retained_projected_read"]
        assert len(writes) == len(reads) and writes
        cases.append(dict(k=shape["k"], tested=inspect(cal, row, list(zip(writes, reads, strict=True))),
                          original=row["finish"], staging_bytes=32 * 1024))
    return dict(sha256=sha256(blob).hexdigest(), cases=cases)


def overlap_control():
    """Find a finite witness with no common barrier between the two transfers."""
    random = Random(20261220)
    for trial in range(1200):
        cal = OverlapTrace(1, 1, 1)

        def job(port, name, *deps):
            return cal.add(port, 0, name, *deps, ticks=random.randrange(1, 10))

        produced = job("matrix", "producer")
        cue = job("vector", "late_receiver_cue")
        refill_a = job("dma", "refill_a", cue)
        store = job("dma", "store_exact", produced)
        other = job("vector", "branch_compute", refill_a)
        refill_b = job("dma", "refill_b", produced)
        intermediate = job("matrix", "other_product", refill_b)
        refill_c = job("dma", "refill_c", intermediate)
        load = job("dma", "load_exact", store, cue)
        use = job("matrix", "late_reader", load)
        read_c = job("vector", "other_consumer", refill_c)
        finish = job("vector", "residual_join", use, other, read_c)
        cal.add("vector", 0, "row_ready", finish, ticks=0)
        record = cal.simulate("fifo")
        starts, ends = cal.traces["fifo"]
        lanes = service_order(cal.tasks, starts)
        if lanes["dma"].index(load) - lanes["dma"].index(store) < 2:
            continue
        result = test_pair(cal.tasks, lanes, record["finish"], (store, load))
        if min(result["store_first"]["finish"], result["load_first"]["finish"]) > result["best_exact"]:
            return dict(trial=trial, tasks=cal.tasks, start=starts, end=ends, result=result)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = dict(radius=RADIUS, gradient=gradient_cases(), shortcut=shortcut_cases(),
                  overlap=overlap_control())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for group in ("gradient", "shortcut"):
        for record in output[group]["cases"]:
            print(group, record.get("label", record.get("k")), [
                (row["packet"], row["original"], row["free_fixed_order"], row["best_exact"],
                 row["store_first"]["finish"], row["load_first"]["finish"], row["invalid"])
                for row in record["tested"]
            ], flush=True)
    print("overlap", output["overlap"], flush=True)


if __name__ == "__main__":
    main()
