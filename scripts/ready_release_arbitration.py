"""Separate ready-list priority, live-reader arbitration, and future knowledge."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import heapq
from itertools import permutations
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
WAN = ROOT / "reports/statistics/2026-12-20-wan-window-reader-calendar/evidence.zip"
LTX = ROOT / "reports/statistics/2026-12-19-last-read-static-controls/result.json"


@dataclass(frozen=True)
class Job:
    name: str
    reads: tuple
    ticks: int
    writes: int = 0


@dataclass(frozen=True)
class Arrival:
    tick: int
    size: int
    duration: int


def bits(ids):
    return sum(1 << i for i in ids)


class Model:
    """One serialized service and mandatory dated intake. Storage is counted at each read."""

    def __init__(self, jobs, arrivals, enabled, capacity, scratch):
        self.jobs = jobs
        self.arrivals = arrivals
        self.enabled = enabled
        self.capacity = capacity
        self.scratch = scratch
        self.goal = (1 << len(jobs)) - 1
        self.parents = [bits(p for p in job.reads if p >= 0) for job in jobs]
        self.raw_needed = [max((-p for p in job.reads if p < 0), default=0) for job in jobs]
        self.raw_readers = [bits(j for j, job in enumerate(jobs) if -i - 1 in job.reads)
                            for i in range(len(arrivals))]
        self.output_readers = [bits(j for j, job in enumerate(jobs) if i in job.reads)
                               for i in range(len(jobs))]

    @lru_cache(maxsize=16384)
    def live(self, admitted, done):
        raw = sum(self.arrivals[i].size for i in range(admitted) if self.raw_readers[i] & ~done)
        work = sum(job.writes for i, job in enumerate(self.jobs)
                   if done & (1 << i) and self.output_readers[i] & ~done)
        return raw + work + self.scratch

    def options(self, admitted, done, time):
        live = self.live(admitted, done)
        upcoming = self.arrivals[admitted] if admitted < len(self.arrivals) else None
        if upcoming and time == upcoming.tick:
            peak = live + upcoming.size
            if peak <= self.capacity:
                yield None, (admitted + 1, done, time + upcoming.duration), peak
            return
        deadline = upcoming.tick if upcoming else float("inf")
        for i, job in enumerate(self.jobs):
            bit = 1 << i
            if bit & done or self.parents[i] & ~done or self.raw_needed[i] > admitted:
                continue
            if self.enabled[i] > time or time + job.ticks > deadline:
                continue
            after = done | bit
            reusable = any(p >= 0 and not self.output_readers[p] & ~after
                           and self.jobs[p].writes >= job.writes for p in job.reads)
            peak = live + (job.writes if not reusable and self.output_readers[i] else 0)
            if peak <= self.capacity:
                yield i, (admitted, after, time + job.ticks), peak

    def idle(self, admitted, done, time):
        next_times = [t for i, t in enumerate(self.enabled) if t > time and not done & (1 << i)]
        if admitted < len(self.arrivals) and self.arrivals[admitted].tick > time:
            next_times.append(self.arrivals[admitted].tick)
        if next_times:
            return admitted, done, min(next_times)

    def done(self, state):
        return state[0] == len(self.arrivals) and state[1] == self.goal

    def check(self, path, initial=(0, 0, 0)):
        state = initial
        high_water = self.live(*initial[:2])
        for action, after, peak in path:
            if action == "wait":
                assert self.idle(*state) == after
            else:
                assert (action, after, peak) in tuple(self.options(*state))
            assert self.live(*after[:2]) <= self.capacity
            state = after
            high_water = max(high_water, peak)
        assert self.done(state)
        return dict(finish=state[-1], peak=high_water,
                    path=[(self.jobs[i].name if isinstance(i, int) else
                           "intake" if i is None else i, state[-1], peak) for i, state, peak in path])

    def exact(self, initial=(0, 0, 0)):
        queue = [(0, initial)]
        path = {initial: None}
        while queue:
            _, state = heapq.heappop(queue)
            if self.done(state):
                edges = []
                while path[state] is not None:
                    previous, action, peak = path[state]
                    edges.append((action, state, peak))
                    state = previous
                return self.check(list(reversed(edges)), initial)
            candidates = list(self.options(*state))
            admitted, done, time = state
            idle = self.idle(*state)
            if idle and not (admitted < len(self.arrivals) and self.arrivals[admitted].tick == time):
                candidates.append(("wait", idle, self.live(admitted, done)))
            for action, after, peak in candidates:
                if after not in path:
                    path[after] = state, action, peak
                    heapq.heappush(queue, (after[-1], after))

    def dispatch(self, order, mode, pressure=0):
        state = (0, 0, 0)
        path = []
        ranks = {number: i for i, number in enumerate(order)}
        while not self.done(state):
            candidates = list(self.options(*state))
            if candidates and candidates[0][0] is None:
                selected = candidates[0]
            else:
                admitted, done, time = state
                selected = None
                if mode == "strict":
                    first = next((i for i in order if not done & (1 << i)), None)
                    selected = next((row for row in candidates if row[0] == first), None)
                elif candidates:
                    def priority(choice):
                        i, after, _ = choice
                        released = self.live(admitted, done) - self.live(*after[:2])
                        # The rule only sees the current live counts and a fixed
                        # tie order. No activation values or future release times.
                        return (-released * pressure, ranks[i])

                    selected = min(candidates, key=priority)
                if selected is None:
                    upcoming = self.arrivals[admitted] if admitted < len(self.arrivals) else None
                    if upcoming and upcoming.tick == time:
                        return None
                    after = self.idle(*state)
                    if after is None:
                        return None
                    selected = ("wait", after, self.live(admitted, done))
            path.append(selected)
            state = selected[1]
        return self.check(path)


def score(results):
    finishes = [r["finish"] for r in results if r is not None]
    peaks = [r["peak"] for r in results if r is not None]
    return (len(results) - len(finishes), max(finishes, default=0), sum(finishes), max(peaks, default=0))


def fixed(histories, menu, mode):
    evaluations = (tuple(model.dispatch(order, mode) for model in histories) for order in menu)
    value, order, results = min((score(results), order, results)
                                for order, results in zip(menu, evaluations, strict=True))
    return dict(order=order, cost=value, outcomes=results)


def calibrate(word):
    # Both branches share a read with one drain, preserving the local
    # last-read handoff. A third input must enter at tick 3.
    jobs = (Job("drain-x", (-1,), 1), Job("drain-y", (-2,), 1),
            Job("matrix-x", (-1,), 2), Job("matrix-y", (-2,), 2),
            Job("use-new-token", (-3,), 1))
    arrivals = (Arrival(0, word, 0), Arrival(1, word, 0), Arrival(4, word, 0))
    menu = tuple(permutations(range(len(jobs))))
    # In the visible condition the first drain retires before both matrix
    # steps are ready. In the hidden condition it arrives after matrix issue
    # must begin. Swap the two drains across otherwise identical histories.
    output = {}
    for family, enables in (
        ("visible", ((1, 5, 2, 2, 4), (5, 1, 2, 2, 4))),
        ("hidden", ((3, 5, 1, 1, 4), (5, 3, 1, 1, 4))),
    ):
        for quota in (2, 3):
            histories = [Model(jobs, arrivals, enable, quota * word, 0) for enable in enables]
            baseline = fixed(histories, menu, "bypass")
            strict = fixed(histories, menu, "strict")
            live = [m.dispatch(tuple(range(len(jobs))), "bypass", pressure=1) for m in histories]
            oracle = [m.exact() for m in histories]
            assert all(x is not None for x in oracle)
            witness = None
            if family == "hidden" and quota == 2:
                # The two intakes and observable job notifications are
                # identical up to tick 1. Check all possible first actions
                # and whether waiting for a notification permits a suffix.
                initial = (2, 0, 1)
                viable = []
                for model in histories:
                    candidates = list(model.options(*initial))
                    assert [i for i, _, _ in candidates] == [2, 3]
                    actions = [jobs[i].name for i, after, _ in candidates
                               if model.exact(after) is not None]
                    if model.exact(model.idle(*initial)) is not None:
                        actions.append("wait")
                    viable.append(actions)
                assert [len(x) for x in viable] == [1, 1]
                assert not set(viable[0]).intersection(viable[1])
                witness = viable
            output[family + "-" + str(quota)] = dict(
                enabled=enables, quota=quota * word,
                bypass=baseline, strict=strict, live=live, oracle=oracle,
                initial_viable_actions=witness)
    assert score(output["visible-2"]["live"])[0] == 0
    assert output["visible-2"]["bypass"]["cost"][0] > 0
    assert score(output["hidden-2"]["live"])[0] > 0
    return output


def wan_controls(data, read_port, capacity, pitch):
    raw = data["raw_frame_bytes"]
    arrivals = tuple(Arrival(i * pitch, raw, raw // data["port"]) for i in range(6))
    jobs = []
    for row in range(4):
        for tap in range(3):
            source = (-(row + tap + 1),)
            preceding = (len(jobs) - 1,) if tap else ()
            jobs.append(Job(f"direct-{row}-{tap}", source + preceding, raw // read_port + 18, 512))
        jobs.append(Job(f"rms-{row}", (len(jobs) - 1,), 4))
    readers = [[j.name for j in jobs if -f - 1 in j.reads] for f in range(6)]
    assert readers == data["readers"]["direct"]

    # All four task orders remain topologically legal whenever their input
    # and readiness constraints allow them. Enumerate every row permutation
    # with each static policy for matrix partials and vector drains.
    menu = []
    for rows in permutations(range(4)):
        order = tuple(r * 4 + t for r in rows for t in range(4))
        menu.extend((order, tuple(r * 4 + t for t in range(4) for r in rows),
                     tuple(sorted(order, key=lambda i: (i % 4 != 3, order.index(i))))))
    menu = sorted(set(menu))
    original = next(row for row in data["cases"] if row["route"] == "direct"
                    and row["policy"] == "lifetime" and row["capacity"] == capacity
                    and row["pitch"] == pitch and row["read_port"] == read_port)
    # Jitter is an external vector-queue opening. Matrix release and data
    # arrivals are unchanged; delays are frozen before applying the rule.
    patterns = [(0, 0, 0, 0)]
    patterns.extend(tuple(pitch * (i + 2) if i == r else 0 for i in range(4)) for r in range(4))
    patterns.extend(tuple(pitch * (i + 3) if i % 2 == r else 0 for i in range(4)) for r in range(2))
    def models(quota):
        return [
            Model(jobs, arrivals, tuple(pattern[i // 4] if i % 4 == 3 else 0
                                        for i in range(len(jobs))), quota, data["scratch"])
            for pattern in patterns
        ]

    histories = models(capacity)
    oracle = [model.exact() for model in histories]
    assert original["feasible"] == (oracle[0] is not None)
    if original["feasible"]:
        assert oracle[0]["finish"] == original["finish"], (oracle[0], original)
    bypass = fixed(histories, menu, "bypass")
    # Freeze the best original fixed priority, and compare it with a
    # per-history clairvoyant at successively smaller physical capacities.
    # Only the actual live-sized neighborhood is needed.
    first_quota = raw + data["scratch"]
    last_quota = bypass["cost"][-1]
    pressure = []
    for quota in range(first_quota, last_quota + 1, 512):
        trials = models(quota)
        ideal = [m.exact() for m in trials]
        frozen = [m.dispatch(bypass["order"], "bypass") for m in trials]
        live = [m.dispatch(tuple(range(len(jobs))), "bypass", pressure=1) for m in trials]
        pressure.append(dict(quota=quota, oracle=score(ideal), frozen=score(frozen), live=score(live),
                             oracle_finish=[r["finish"] if r is not None else None for r in ideal],
                             frozen_finish=[r["finish"] if r is not None else None for r in frozen],
                             live_finish=[r["finish"] if r is not None else None for r in live]))
    return dict(read_port=read_port, pitch=pitch, capacity=capacity,
                vector_release=patterns, nominal_checks=original["finish"],
                bypass=bypass, strict=fixed(histories, menu, "strict"),
                live=[m.dispatch(tuple(range(len(jobs))), "bypass", pressure=1) for m in histories],
                oracle=oracle, priority_orders=len(menu), pressure=pressure)


def run():
    record = json.loads(ZipFile(WAN).read("result.json"))
    ltx = json.loads(LTX.read_bytes())
    # Eight KiB of paired operands are removed in the existing LTX layout.
    # A two-vector 512-byte handoff is one 1 KiB unit in our small fixture.
    assert ltx["queue"]["norm"] == 29356
    checks = calibrate(1024)
    transfer = [wan_controls(record, *case) for case in ((32, 12288, 640), (128, 16384, 384))]
    return dict(status="complete", ltx_sha256=sha256(LTX.read_bytes()).hexdigest(),
                wan_sha256=sha256(WAN.read_bytes()).hexdigest(), calibration=checks, transfer=transfer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")
    for name, row in [*evidence["calibration"].items(), *enumerate(evidence["transfer"])]:
        print(name, row["strict"]["cost"], row["bypass"]["cost"], score(row["live"]), score(row["oracle"]))


if __name__ == "__main__":
    main()
