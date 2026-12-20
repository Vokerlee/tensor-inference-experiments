"""Audit protected last-reader release bounds on frozen mixed-operator graphs."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path

from check_transfer_insertion_windows import RecordSchedules, reachable, service_order
from gradient_streamed_landing import ROOT, ROWS, exact_source, independent_source, make_calendar, prepare
from residual_k_service_calendar import Calendar, PRIORITIES
from sdxl_groupnorm_prefix_calendar import DEPENDENCY, SOURCE_CHANNELS, TailCalendar
from sdxl_prefix_queue_observation import ARCHIVE, run


GRADIENT = ROOT / "reports/statistics/2026-12-20-gradient-line-ownership/result.json.gz"


class Traced(RecordSchedules, Calendar):
    pass


class TracedTail(RecordSchedules, TailCalendar):
    pass


class TraceFactory:
    def __init__(self, calendar):
        self.calendar = calendar
        self.cal = None

    def __call__(self, *args):
        self.cal = self.calendar(*args)
        return self.cal


def order_graph(parents):
    descendants = defaultdict(list)
    counts = {i: len(preds) for i, preds in parents.items()}
    for i, preds in parents.items():
        for pred in preds:
            descendants[pred].append(i)
    queue = [i for i, degree in counts.items() if not degree]
    heapq.heapify(queue)
    order = []
    while queue:
        i = heapq.heappop(queue)
        order.append(i)
        for child in descendants[i]:
            counts[child] -= 1
            if counts[child] == 0:
                heapq.heappush(queue, child)
    assert len(order) == len(parents)
    return order


def simulate(tasks, parents, durations, rates, priorities):
    cal = Traced(rates["dma"], rates["result"], rates["matrix"])
    cal.rates.update(rates)
    mapping = {}
    for i in order_graph(parents):
        lane, _, name, _ = tasks[i]
        mapping[i] = cal.add(lane, 0, name, *(mapping[j] for j in parents[i]), ticks=durations[i])
    cal.add("vector", 0, "row_ready", *mapping.values(), ticks=0)
    picked = min((cal.simulate(p) for p in priorities), key=lambda v: (v["finish"], v["policy"]))
    starts, finishes = cal.traces[picked["policy"]]
    return ({i: starts[k] for i, k in mapping.items()},
            {i: finishes[k] for i, k in mapping.items()}, picked["policy"])


def an_order(tasks, starts, durations, members):
    lanes = defaultdict(list)
    for i in members:
        if durations[i]:
            lanes[tasks[i][0]].append(i)
    return [sorted(lane, key=starts.__getitem__) for lane in lanes.values()]


def chain(parents, orders):
    for lane in orders:
        for first, later in zip(lane, lane[1:]):
            parents[later].add(first)


def snapshot(tasks, starts, finishes, now):
    completed = {i for i, end in enumerate(finishes) if end <= now}
    running = {i for i, (start, end) in enumerate(zip(starts, finishes, strict=True))
               if start < now < end}
    remaining = set(range(len(tasks))) - completed
    durations = {i: finishes[i] - now if i in running else tasks[i][1] for i in remaining}
    parents = {i: set(tasks[i][3]) & remaining for i in remaining}
    occupants = {tasks[i][0]: i for i in running}
    assert len(occupants) == len(running)
    for i in remaining - running:
        lane = tasks[i][0]
        if lane in occupants and (durations[i] or tasks[i][2] == "slab_append"):
            parents[i].add(occupants[lane])
    assert not any(parents[i] for i in running)
    return remaining, running, durations, parents


def bounded(tasks, durations, running, encoded):
    lengths = dict(durations)
    for i in lengths.keys() - running:
        name = tasks[i][2]
        if name == "encode_or_raw":
            # 256 BF16 words, two passes at 128 values/tick, and control.
            lengths[i] = 5
        elif name == "slab_append":
            # A 512 B payload plus two header bytes can reach two lines.
            # The extra tick also covers a carried byte after this append.
            encoding = [p for p in tasks[i][3] if tasks[p][2] == "encode_or_raw"]
            assert len(encoding) == 1
            if encoding[0] in durations:
                lengths[i] = 33
        assert lengths[i] >= durations[i]
    if not encoded:
        assert lengths == durations
    return lengths


def query(cal, record, target, now, budget, *, encoded=False):
    tasks = cal.tasks
    starts, ends = cal.traces[record["policy"]]
    remain, running, durations, parents = snapshot(tasks, starts, ends, now)
    if target not in remain:
        return dict(observed=now, target=target, operation=tasks[target][2], budget=budget,
                    ports=[], commands=0, residual_in_flight=0, optimistic=0, certified=0,
                    static_release=0, protected_release=0, unreserved_release=0,
                    static_finish=record["finish"], unreserved_finish=record["finish"],
                    protected_finish=record["finish"], protected_policy=record["policy"], admitted=True)
    closure = reachable(parents, target) | {target}
    ports = {tasks[i][0] for i in closure if durations[i] or tasks[i][2] == "slab_append"}
    caps = bounded(tasks, durations, running, encoded)
    isolated = {i: parents[i] & closure for i in closure}
    begin, finish, _ = simulate(tasks, isolated, caps, cal.rates, ("fifo",))
    _, nominal_finish, _ = simulate(tasks, isolated, durations, cal.rates, ("fifo",))
    reservation = an_order(tasks, begin, caps, closure)
    committed = {i: preds.copy() for i, preds in parents.items()}
    chain(committed, reservation)
    last_on_port = {tasks[lane[-1]][0]: lane[-1] for lane in reservation}
    for i in remain - closure - running:
        lane = tasks[i][0]
        if durations[i] and lane in last_on_port:
            committed[i].add(last_on_port[lane])

    _, guaranteed, issued_policy = simulate(tasks, committed, durations, cal.rates, PRIORITIES)
    _, unreserved, _ = simulate(tasks, parents, durations, cal.rates, PRIORITIES)
    # Opposite bound: replay unchanged static issue order with no loan.
    original = {i: preds.copy() for i, preds in parents.items()}
    chain(original, an_order(tasks, starts, durations, remain))
    _, static, _ = simulate(tasks, original, durations, cal.rates, ("fifo",))
    assert all(static[i] + now == ends[i] for i in remain)
    assert guaranteed[target] <= finish[target] <= sum(caps[i] for i in closure)
    head = sum(durations[i] for i in running & closure)
    return dict(observed=now, target=target, operation=tasks[target][2], budget=budget,
                ports=sorted(ports), commands=len(closure), residual_in_flight=head,
                optimistic=nominal_finish[target], certified=finish[target],
                static_release=static[target], protected_release=guaranteed[target],
                unreserved_release=unreserved[target], unreserved_finish=now + max(unreserved.values()),
                static_finish=record["finish"], protected_finish=now + max(guaranteed.values()),
                protected_policy=issued_policy, admitted=finish[target] <= budget)


def gradient():
    saved = gzip.decompress(GRADIENT.read_bytes())
    data = json.loads(saved)
    cohort = data["cases"][0]
    primary, _ = exact_source([cohort["offset"]])
    independent, _ = independent_source()
    cases = []
    for case, source in ((cohort, primary[0]), (data["cases"][-1], independent)):
        reference = next(w["best_shared"] for w in case["widths"] if w["width"] == 512)
        factory = TraceFactory(Traced)
        prepared = prepare(source, line_bytes=512, across_panels=True)
        record = make_calendar(source, prepared, "K-major", 4, True, 2, "slab",
                               line_bytes=512, ordered_lines=True, control_ticks=1,
                               directory=False, carry_byte=True, calendar_type=factory)
        assert reference["completions_sha256"] == record["completions_sha256"]
        assert reference["finish"] == record["finish"]
        tasks = factory.cal.tasks
        _, ends = factory.cal.traces[record["policy"]]
        issues = [i for i, task in enumerate(tasks) if task[2] == "fc2_issue"]
        retires = [i for i, task in enumerate(tasks) if task[2] == "slab_append"]
        assert len(issues) == len(retires)
        rows = []
        for ordinal in (0, len(issues) // 2, len(issues) - 1):
            append = retires[ordinal]
            encoding, = (i for i in tasks[append][3] if tasks[i][2] == "encode_or_raw")
            local_end = append + 1 if tasks[append + 1][2] == "tail_carry_byte" else append
            target = local_end + 1
            assert tasks[target][2] == "barrier" and local_end in tasks[target][3]
            # 16 ticks are one RAW_BYTES landing at 32 B/tick.
            rows.append(dict(cut="fc2_done", packet=ordinal,
                             **query(factory.cal, record, target, ends[issues[ordinal]], 16, encoded=True)))
            rows.append(dict(cut="encoded", packet=ordinal,
                             **query(factory.cal, record, target, ends[encoding], 16, encoded=True)))
        cases.append(dict(label=case["offset"], finish=record["finish"], rows=rows))
    return dict(sha256=sha256(saved).hexdigest(), cases=cases)


def shortcut():
    saved = ARCHIVE.read_bytes()
    source = DEPENDENCY.read_bytes()
    cut, = (c for c in json.loads(source)["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    cases = []
    for case in json.loads(saved)["results"]:
        if case["dma"] != 128:
            continue
        tails = case["tails"]
        for mode, template in (("single", (2, (tails - 1,), (False,), False, False, False)),
                               ("pair", (2, (0, tails - 1), (False, False), False, False, True))):
            factory = TraceFactory(TracedTail)
            record = run(contract, 128, tails, template, calendar_type=factory)
            reference = case["best"]["single" if mode == "single" else "pair_resident"]
            assert record["completions_sha256"] == reference["completions_sha256"]
            tasks = factory.cal.tasks
            _, ends = factory.cal.traces[record["policy"]]
            stats, = [i for i, task in enumerate(tasks) if task[2] == "second_stats"]
            last_reads = [i for i, task in enumerate(tasks) if task[2] == "shortcut_join_read"]
            rows = []
            for target in last_reads:
                ready = max(ends[j] for j in tasks[target][3])
                rows.append(dict(cut="spatial_root", **query(factory.cal, record, target, ends[stats], 8424)))
                rows.append(dict(cut="shortcut_ready", **query(factory.cal, record, target, ready, 8424)))
            cases.append(dict(tails=tails, mode=mode, finish=record["finish"], rows=rows))
    return dict(sha256=sha256(saved).hexdigest(), cases=cases)


def counterexample():
    cal = Traced(1, 1, 1)
    producer = cal.add("vector", 0, "producer", ticks=8)
    visible_cue = cal.add("matrix", 0, "unrelated_release", ticks=1)
    late = cal.add("result", 0, "late_request", visible_cue, ticks=19)
    reader = cal.add("result", 0, "last_read", producer, ticks=4)
    cal.add("vector", 0, "row_ready", reader, late, ticks=0)
    record = cal.simulate("fifo")
    row = query(cal, record, reader, 0, 12)
    assert row["certified"] == row["protected_release"] == 12 < row["static_release"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("gradient", "shortcut"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = gradient() if args.group == "gradient" else shortcut()
    result = dict(group=args.group, evidence=evidence, control=counterexample())
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    for case in evidence["cases"]:
        print({k: v for k, v in case.items() if k != "rows"},
              [tuple(r[k] for k in ("certified", "static_release", "protected_release",
                                   "static_finish", "protected_finish")) for r in case["rows"]], flush=True)


if __name__ == "__main__":
    main()
