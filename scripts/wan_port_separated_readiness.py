"""Compare prefix dispatch with compulsory ingress on shared or separate banks."""

import argparse
from bisect import bisect_right
from dataclasses import replace
from hashlib import sha256
import heapq
from itertools import product
import json
from pathlib import Path

from wan_subframe_last_read import CHUNK, INPUT_PORT, PARTS, Model, ROOT, Scenario, VECTOR, verify_capture


PRIOR = ROOT / "reports/statistics/2026-12-20-wan-subframe-last-read/result.json"
WRITE = CHUNK // INPUT_PORT


class PortCalendar(Model):
    """Use one dispatch at a time and allow independent writes during compute."""

    def __init__(self, route, scenario, split, shared):
        super().__init__(route, scenario, split)
        self.shared = shared
        self.completions = tuple(start + WRITE for start in self.arrivals)

    def collision(self, start, end):
        return start < end and any(
            start < write_end and write_start < end
            for write_start, write_end in zip(self.arrivals, self.completions)
        )

    def read_end(self, start, ticks):
        end = start + ticks
        if self.shared and self.collision(start, end):
            return None
        return end

    def dispatch_starts(self, time):
        first = bisect_right(self.completions, time)
        return (time, *self.completions[first:])

    def dispatches(self, done, time):
        # Admission or a source conflict can only change at a write completion.
        # Earlier completion of the same dispatch dominates any later one.
        emitted = set()
        for start in self.dispatch_starts(time):
            admitted = bisect_right(self.completions, start)
            reserved = bisect_right(self.arrivals, start)
            if self.live(reserved, done) > self.scenario.capacity:
                break
            for after, finish, action, peak, feedback, _ in self.choices(
                (admitted, done), start, dispatch_only=True
            ):
                if action in emitted:
                    continue
                i, begin, end = action
                nominal = self.source_read_ticks(self.jobs[i], begin, end)
                read_end = self.read_end(start, nominal)
                if read_end is None:
                    continue
                finish += read_end - start - nominal
                # Charge any intake that starts while operands remain live.
                # At an exact tie allocate the arriving portion before release.
                last = bisect_right(self.arrivals, finish)
                reservation = peak - self.live(admitted, done)
                peak = self.live(last, done) + reservation
                if peak <= self.scenario.capacity:
                    emitted.add(action)
                    yield after[1], (start, read_end, finish, action, peak, feedback)

    def solve(self):
        initial = (0,) * len(self.jobs)
        finish_times = {initial: 0}
        predecessors = {}
        frontier = [(0, initial)]
        while frontier:
            time, done = heapq.heappop(frontier)
            if time != finish_times[done]:
                continue
            if done == self.sizes:
                return self.audit_path(done, predecessors, len(finish_times))
            for after, event in self.dispatches(done, time):
                finish = event[2]
                if finish < finish_times.get(after, float("inf")):
                    finish_times[after] = finish
                    predecessors[after] = done, event
                    heapq.heappush(frontier, (finish, after))
        return dict(feasible=False, states=len(finish_times))

    def audit_path(self, done, predecessors, states):
        events = []
        while done in predecessors:
            done, event = predecessors[done]
            events.append(event)
        events.reverse()
        done = [0] * len(self.jobs)
        previous = 0
        for start, read_end, finish, (i, begin, end), peak, _ in events:
            job = self.jobs[i]
            assert previous <= start <= read_end <= finish and done[i] == begin
            assert all(done[parent] == self.sizes[parent] for parent in job.parents)
            assert all(self.completions[frame * PARTS + end - 1] <= start for frame in job.frames)
            assert self.split or end == self.sizes[i]
            assert self.read_end(start, self.source_read_ticks(job, begin, end)) == read_end
            assert self.live(bisect_right(self.arrivals, finish), tuple(done)) <= peak <= self.scenario.capacity
            done[i] = end
            previous = finish
        assert tuple(done) == self.sizes and previous >= self.completions[-1]
        return dict(feasible=True, finish=previous, peak=max(event[4] for event in events), states=states,
                    feedback_bytes=sum(event[5] for event in events), calendar=events)


def evaluate(route, scenario, split, shared):
    model = PortCalendar(route, scenario, split, shared)
    result = model.solve()
    model.live.cache_clear()
    return result


def minimum(route, scenario, split, shared, best):
    lo, hi = 1, best["peak"] // VECTOR
    witness = best
    while lo < hi:
        mid = (lo + hi) // 2
        test = evaluate(route, replace(scenario, capacity=mid * VECTOR), split, shared)
        if test["feasible"]:
            witness = test
            hi = mid
        else:
            lo = mid + 1
    assert witness["peak"] == lo * VECTOR
    return witness


def run():
    data = PRIOR.read_bytes()
    prior = json.loads(data)
    capture = verify_capture()
    assert capture == prior["capture"]
    cases = []
    for route, separation in product(("direct", "winograd"), (48, 128)):
        scenario = Scenario(640, separation, 16 * 1024, 128)
        control = next(row for row in prior["results"]
                       if row["route"] == route and row["scenario"] == vars(scenario))
        for split, shared in product((False, True), repeat=2):
            serial = next(row for row in control["comparison"]
                          if row["split"] == split and row["feedback"] and not row["programs"])
            result = evaluate(route, scenario, split, shared)
            assert result["feasible"]
            floor = minimum(route, scenario, split, shared, result)
            print(route, separation, split, shared, serial["finish"], result["finish"], floor["peak"], flush=True)
            cases.append(dict(route=route, scenario=vars(scenario), split=split, shared=shared,
                              serial_ticks=serial["finish"], result=result, capacity_floor=floor))
    return dict(capture=capture, prior_sha256=sha256(data).hexdigest(), cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
