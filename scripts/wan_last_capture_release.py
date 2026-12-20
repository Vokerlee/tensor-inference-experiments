"""Allow exact raw retirement after its last streamed source capture."""

import argparse
from bisect import bisect_right
from dataclasses import replace
import gzip
import json
from pathlib import Path

from wan_port_separated_readiness import ROOT
from wan_striped_ingress import StripedCalendar
from wan_subframe_last_read import CHUNK, PARTS, RESULT_PORT, SCRATCH, Scenario, VECTOR


PORT_ARCHIVE = ROOT / "reports/statistics/2026-12-20-wan-port-readiness/result.json.gz"
BANK_ARCHIVE = ROOT / "reports/statistics/2026-12-20-wan-striped-ingress/result.json.gz"
STRIPES = CHUNK // VECTOR


class CaptureCalendar(StripedCalendar):
    def __init__(self, route, scenario, depth, early, first_deadline, feed):
        super().__init__(route, scenario, True, depth)
        self.early = early
        self.first_deadline = first_deadline
        self.feed = feed

    def capture_end(self, start, beats):
        if self.depth:
            return self.read_end(start, beats)
        while self.collision(start, start + beats):
            index = bisect_right(self.completions, start)
            start = self.completions[index]
        return start + beats

    def action_timeline(self, done, start, i, begin, end, feedback, nominal_finish):
        job = self.jobs[i]
        if not job.frames:
            return nominal_finish, start, ()
        if self.feed != "stripes":
            read = self.source_read_ticks(job, begin, end)
            captured = self.capture_end(start, read)
            retires = tuple((frame * PARTS + part, captured)
                            for frame in job.frames for part in range(begin, end)
                            if all(reader == i or done[reader] > part for reader in self.readers[frame]))
            return nominal_finish + captured - start - read, captured, retires
        assert len(job.frames) * VECTOR <= SCRATCH
        ticks = len(job.frames) * VECTOR // self.scenario.read
        math, rest = divmod(job.math_ticks, PARTS * STRIPES)
        assert not rest
        ready = start
        retires = []
        last_capture = start
        for part in range(begin, end):
            for _ in range(STRIPES):
                last_capture = self.capture_end(ready, ticks)
                ready = last_capture + math
            for frame in job.frames:
                if all(reader == i or done[reader] > part for reader in self.readers[frame]):
                    retires.append((frame * PARTS + part, last_capture))
        return ready + feedback // RESULT_PORT, last_capture, tuple(retires)

    def peak_for_action(self, done, start, finish, reservation, retired):
        # Before the action starts it cannot already have retired a source.
        # Between intake events, retirement can only lower this peak.
        def live_at(tick):
            reserved = bisect_right(self.arrivals, tick)
            freed = sum(read < tick for _, read in retired) if self.early else 0
            return self.live(reserved, done) + reservation - freed * CHUNK

        return max(live_at(t) for t in (start, *self.arrivals[bisect_right(self.arrivals, start):
                                                              bisect_right(self.arrivals, finish)]))

    def dispatches(self, done, time):
        emitted = set()
        for start in (time, *self.completions[bisect_right(self.completions, time):]):
            if self.live(bisect_right(self.arrivals, start), done) > self.scenario.capacity:
                break
            admitted = bisect_right(self.completions, start)
            for after, nominal, action, peak, feedback, _ in self.choices(
                (admitted, done), start, dispatch_only=True
            ):
                if action in emitted:
                    continue
                i, begin, end = action
                finish, last_capture, retired = self.action_timeline(done, start, i, begin, end, feedback, nominal)
                if self.jobs[i].receiver and not any(done[j] for j, job in enumerate(self.jobs) if job.receiver):
                    if finish > self.first_deadline:
                        continue
                reserve = peak - self.live(admitted, done)
                if self.feed == "burst":
                    staged = (end - begin) * len(self.jobs[i].frames) * CHUNK
                    reserve += max(0, staged - SCRATCH)
                actual = self.peak_for_action(done, start, finish, reserve, retired)
                if actual <= self.scenario.capacity:
                    emitted.add(action)
                    yield after[1], (start, last_capture, finish, action, actual, feedback, retired)

    def audit_path(self, done, predecessors, states):
        events = []
        while done in predecessors:
            done, event = predecessors[done]
            events.append(event)
        events.reverse()
        done = [0] * len(self.jobs)
        finish = 0
        first = None
        first_use = None
        early_retires = []
        for start, read_end, end, action, peak, feedback, retired in events:
            i, first_part, last_part = action
            job = self.jobs[i]
            assert finish <= start <= read_end <= end
            assert done[i] == first_part and all(done[p] == self.sizes[p] for p in job.parents)
            assert all(self.completions[f * PARTS + last_part - 1] <= start for f in job.frames)
            own = {f * PARTS + part for f in job.frames for part in range(first_part, last_part)}
            releasable = {p for p in own if all(j == i or done[j] > p % PARTS for j in self.readers[p // PARTS])}
            assert releasable == {p for p, _ in retired}
            if first_use is None:
                for p in sorted(own - releasable):
                    remaining = [self.jobs[j].name for j in self.readers[p // PARTS] if j != i and done[j] <= p % PARTS]
                    if remaining:
                        first_use = dict(portion=p, reader=job.name, other_readers=remaining, capture=read_end)
                        break
            incoming = self.arrivals[bisect_right(self.arrivals, start):bisect_right(self.arrivals, end)]
            stranded = [(p, read, arrival) for p, read in retired for arrival in incoming if read < arrival]
            early_retires.extend(stranded)
            if job.receiver and first is None:
                first = end
            assert peak <= self.scenario.capacity
            done[i] = last_part
            finish = end
            assert self.live(bisect_right(self.arrivals, finish), tuple(done)) <= self.scenario.capacity
        assert tuple(done) == self.sizes and finish >= self.completions[-1]
        assert first <= self.first_deadline
        return dict(feasible=True, states=states, first=first, finish=finish,
                    peak=max(event[4] for event in events) + self.queue,
                    feedback_bytes=sum(event[5] for event in events),
                    premature_release=first_use, shortened_lifetimes=early_retires, calendar=events)


def original(route, spacing):
    if spacing == 48:
        archive = json.loads(gzip.decompress(BANK_ARCHIVE.read_bytes()))
        row = next(r for r in archive["rows"] if r["route"] == route and r["split"] and r["depth"] == 2)
        return Scenario(**archive["scenario"]), row["capacity_floor"], 2
    archive = json.loads(gzip.decompress(PORT_ARCHIVE.read_bytes()))
    row = next(r for r in archive["cases"] if r["route"] == route and r["split"] and r["shared"]
               and r["scenario"]["separation"] == spacing)
    return Scenario(**row["scenario"]), row["capacity_floor"], 0


def solve(route, scenario, depth, early, deadline, *, feed="stripes"):
    model = CaptureCalendar(route, scenario, depth, early, deadline, feed)
    result = model.solve()
    model.live.cache_clear()
    model.read_end.cache_clear()
    return result


def compare(route):
    conditions = ((48, 14 * 1024), (128, 12 * 1024)) if route == "winograd" else ((128, 4 * 1024),)
    rows = []
    for spacing, low in conditions:
        scenario, reference, depth = original(route, spacing)
        check = CaptureCalendar(route, scenario, depth, True, float("inf"), "stripes")
        first = min(event[2] for event in reference["calendar"] if check.jobs[event[3][0]].receiver)
        cases = []
        for cap in sorted({low, reference["peak"]}):
            candidate = replace(scenario, capacity=cap)
            plans = {label: solve(route, candidate, depth, early, first)
                     for label, early in (("hold", False), ("capture", True))}
            assert all(row["peak"] <= cap for row in plans.values() if row["feasible"])
            cases.append(dict(cap=cap, plans=plans))
            print(route, spacing, cap, first, reference["finish"],
                  [(key, result.get("finish"), result.get("peak")) for key, result in plans.items()], flush=True)
        rows.append(dict(spacing=spacing, depth=depth, reference=dict(first=first, finish=reference["finish"],
                         peak=reference["peak"]), cases=cases))
    return rows


def feed_followup():
    cases = []
    for spacing, low in ((48, 14 * 1024), (128, 12 * 1024)):
        scenario, reference, depth = original("winograd", spacing)
        check = CaptureCalendar("winograd", scenario, depth, True, float("inf"), "stripes")
        first = min(event[2] for event in reference["calendar"] if check.jobs[event[3][0]].receiver)
        for capacity in (low, reference["peak"]):
            trial = replace(scenario, capacity=capacity)
            estimates = {}
            for feed in ("stripes", "burst", "unpriced_burst"):
                strict = solve("winograd", trial, depth, True, first, feed=feed)
                free = solve("winograd", trial, depth, True, float("inf"), feed=feed)
                estimates[feed] = dict(protected=strict, unconstrained=free)
            cases.append(dict(spacing=spacing, capacity=capacity, original_first=first,
                              original_final=reference["finish"], estimates=estimates))
            print(spacing, capacity, [(k, v["protected"].get("finish"), v["unconstrained"].get("finish"))
                                     for k, v in estimates.items()], flush=True)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=("direct", "winograd"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feed-followup", action="store_true")
    args = parser.parse_args()
    result = feed_followup() if args.feed_followup else compare(args.route)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
