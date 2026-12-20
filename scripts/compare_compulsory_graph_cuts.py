"""Screen matrix/vector placements using port demand at required graph cuts."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from residual_k_service_calendar import Shape
from sana_cohort_qkv_release import (
    ARCHIVE as SANA_LAYOUT, CAPACITY, PARENT as SANA_RECEIVER, RATES,
    ChainedCalendar, ChainedProjection, make_fit, phased_tail, realize_fit, starters,
)
from sana_ordered_consumer import REPORTS
from wan_subframe_last_read import CHUNK, INPUT_PORT, PARTS, Model, Scenario
from wan_window_reader_calendar import SCRATCH


SANA = REPORTS / "2026-12-20-sana-cohort-qkv-release/result.json"
WAN = REPORTS / "2026-12-20-wan-subframe-last-read/result.json"
FIRST_DEADLINES = (650_000, 800_000, 900_000)


@dataclass(frozen=True)
class Job:
    port: str
    duration: int
    deps: tuple
    release: int = 0


def earliest_slot(time, duration, blocked):
    for start, stop in blocked:
        if time + duration <= start:
            break
        if time < stop:
            time = stop
    return time


def releases(jobs, blocked=()):
    starts = []
    for job in jobs:
        lower = max((starts[i] + jobs[i].duration for i in job.deps), default=0)
        starts.append(earliest_slot(max(lower, job.release), job.duration, blocked))
    return starts


def closure(jobs, leaves):
    seen = set(leaves)
    pending = list(leaves)
    while pending:
        for i in jobs[pending.pop()].deps:
            if i not in seen:
                pending.append(i)
                seen.add(i)
    return seen


def free_time(start, end, blocked):
    return end - start - sum(max(0, min(end, b) - max(start, a)) for a, b in blocked)


def demand(jobs, earliest, targets, blocked=(), anchors=17):
    """Test necessary release, dependency and exclusive-port service at deadlines."""
    subset = closure(jobs, targets)
    latest = dict(targets)
    ports = {}
    for i in sorted(subset, reverse=True):
        job = jobs[i]
        end = latest[i]
        if earliest[i] + job.duration > end:
            return dict(reason="dependency", bound=earliest[i] + job.duration, deadline=end)
        for j in job.deps:
            latest[j] = min(latest.get(j, end), end - job.duration)
        if job.duration:
            ports.setdefault(job.port, []).append((earliest[i], end, job.duration))
    for port, service in ports.items():
        cuts = sorted({t[0] for t in service})
        if len(cuts) > anchors:
            cuts = [cuts[i * (len(cuts) - 1) // (anchors - 1)] for i in range(anchors)]
        by_end = sorted(service, key=lambda x: x[1])
        for a in cuts:
            busy = 0
            for ready, b, ticks in by_end:
                if ready >= a:
                    busy += ticks
                    supply = free_time(a, b, blocked)
                    if busy > supply:
                        return dict(reason="port", port=port, window=[a, b], demand=busy, supply=supply)
    return None


class CutCalendar(ChainedCalendar):
    """Inspect task and cut proofs before the existing calendar runs."""

    def __init__(self, quota, narrow, bounds):
        super().__init__(quota, narrow)
        self.bounds = bounds
        self.proofs = None

    def simulate(self, policy, capture_rows=False):
        if self.proofs is None:
            jobs = tuple(Job(port, ticks, tuple(deps)) for port, ticks, _, deps in self.tasks)
            earliest = releases(jobs)
            first = self.tiles[0]
            sinks = set(range(len(jobs))) - {i for job in jobs for i in job.deps}
            self.proofs = {}
            for cut, finish in self.bounds.items():
                target = {i: finish for i in sinks}
                target[first] = min(target.get(first, cut), cut)
                self.proofs[cut] = dict(
                    first=demand(jobs, earliest, {first: cut}),
                    finish=demand(jobs, earliest, {i: finish for i in sinks}),
                    both=demand(jobs, earliest, target),
                )
        return super().simulate(policy, capture_rows)


def sana_cases(archive, raw, native):
    shape = Shape(**raw["shape"])
    baseline = next(c for c in raw["results"] if c["profile"] == "narrow")
    cap = next(c for c in baseline["capacities"] if c["capacity"] == CAPACITY)
    tail = phased_tail(shape, native["geometry"],
                       dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))
    suffix = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    incumbent = {d["deadline"]: d["best"]["qk_export"]
                 for d in archive["winners"]["exact"]["deadlines"] if d["deadline"] in FIRST_DEADLINES}
    output = []
    for label, plan, narrow in starters(shape, cap):
        fit = make_fit(shape, plan, 2, narrow)
        if fit is None:
            continue
        for early, recycle in ((False, False), (True, True)):
            cal = CutCalendar(2, narrow, {cut: limit - suffix - 1 for cut, limit in incumbent.items()})
            witness = realize_fit(shape, fit, label, narrow, 2, True, early,
                                  tail, cal, ChainedProjection, recycle=recycle)
            if witness is None:
                continue
            assert witness in archive["cases"]
            for cut, result in cal.proofs.items():
                better = any(s["first_qkv_tile"] <= cut and s["qk_export"] < incumbent[cut]
                             for s in witness["schedules"])
                assert not (better and result["both"])
            output.append(dict(label=label, narrow=narrow, early=early, recycle=recycle,
                               result_bytes=witness["result_bytes"], controls=witness["schedules"], proofs=cal.proofs))
        print("SANA", label, len(output), flush=True)
    return dict(incumbent=incumbent, cases=output)


def wan_jobs(model):
    """Relax optional stores and keep only compulsory arithmetic and source service."""
    jobs = []
    progress = {}
    intake = CHUNK // INPUT_PORT
    for i, job in enumerate(model.jobs):
        parts = PARTS if job.frames and model.split else 1
        length = PARTS if job.frames else 1
        for t in range(parts):
            begin, end = t * length // parts, (t + 1) * length // parts
            start = model.arrivals[max(job.frames) * PARTS + end - 1] + intake if job.frames else 0
            required = [progress[parent][-1] for parent in job.parents]
            if t:
                required.append(progress[i][-1])
            work = job.math_ticks * (end - begin) // length + model.source_read_ticks(job, begin, end)
            progress.setdefault(i, []).append(len(jobs))
            jobs.append(Job("serial", work, tuple(required), start))
    readers = [tuple(progress[job][i % PARTS if model.split else -1] for job in model.readers[i // PARTS])
               for i in range(len(model.arrivals))]
    return tuple(jobs), readers, progress


def wan_floor(model):
    jobs, readers, progress = wan_jobs(model)
    blocked = tuple((start, start + CHUNK // INPUT_PORT) for start in model.arrivals)
    earliest = releases(jobs, blocked)
    cuts = []
    for i, cut in enumerate(model.arrivals):
        possible = [j for j in range(i) if all(earliest[k] + jobs[k].duration <= cut for k in readers[j])]
        cache = {}
        # Each candidate retirement requires all of its readers, with the
        # corresponding common ancestors counted just once.
        maximum = len(possible)
        while maximum:
            feasible = False
            for selected in combinations(possible, maximum):
                required = frozenset(k for j in selected for k in readers[j])
                if required not in cache:
                    cache[required] = demand(jobs, earliest, dict.fromkeys(required, cut), blocked)
                if cache[required] is None:
                    feasible = True
                    break
            if feasible:
                break
            maximum -= 1
        raw_floor = SCRATCH + (i + 1 - maximum) * CHUNK
        best_joint = SCRATCH + (i + 1) * CHUNK
        # A produced value must still exist if even the first consuming
        # dispatch of any child cannot finish by the new intake.
        waiting = [(frozenset(progress[j]), job.bytes_out)
                   for j, job in enumerate(model.jobs)
                   if any(earliest[progress[child][0]] + jobs[progress[child][0]].duration > cut
                          for child in model.children[j])]
        for retired in range(maximum, 0, -1):
            raw = SCRATCH + (i + 1 - retired) * CHUNK
            if raw >= best_joint:
                break
            for selected in combinations(possible, retired):
                required = frozenset(k for j in selected for k in readers[j])
                if required not in cache:
                    cache[required] = demand(jobs, earliest, dict.fromkeys(required, cut), blocked)
                if cache[required] is not None:
                    continue
                finished = closure(jobs, required)
                intermediate = sum(size for producers, size in waiting if not producers.isdisjoint(finished))
                best_joint = min(best_joint, raw + intermediate)
        assert raw_floor <= best_joint
        cuts.append(dict(tick=cut, release_only=SCRATCH + (i + 1 - len(possible)) * CHUNK,
                         paid=raw_floor, live=best_joint, tested=len(cache)))
    return cuts


def wan_cases(archive):
    records = []
    by_case = {(r["route"], r["scenario"]["read"], r["scenario"]["separation"], r["split"]):
               r["minimum"]["capacity"] for r in archive["minima"] if r["minimum"] is not None}
    controls = {(r["route"], r["scenario"]["read"], r["scenario"]["separation"],
                 r["scenario"]["capacity"], c["split"]): c
                for r in archive["results"] for c in r["comparison"]
                if c["feedback"] and not c["programs"]}
    for separation in (CHUNK // INPUT_PORT, 8 * 16):
        for rate in (32, 128):
            scenario = Scenario(640, separation, 16 * 1024, rate)
            for route in ("direct", "winograd"):
                for split in (False, True):
                    model = Model(route, scenario, split, feedback=True)
                    cuts = wan_floor(model)
                    paid = max(c["paid"] for c in cuts)
                    release = max(c["release_only"] for c in cuts)
                    live = max(c["live"] for c in cuts)
                    key = (route, rate, separation, split)
                    minimum = by_case.get(key)
                    if minimum is not None:
                        assert release <= paid <= live <= minimum
                    observed = {}
                    for cap in (12 * 1024, 16 * 1024):
                        previous = controls.get((route, rate, separation, cap, split))
                        if previous is None:
                            continue
                        feasible = previous["feasible"]
                        assert not (live > cap and feasible)
                        observed[str(cap)] = feasible
                    records.append(dict(route=route, scenario=vars(scenario), split=split, cuts=cuts,
                                        paid=paid, live=live, release=release, archived_minimum=minimum, observed=observed))
                    print("Wan", key, release, paid, live, minimum, flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = (SANA, SANA_LAYOUT, SANA_RECEIVER, WAN)
    data = [path.read_bytes() for path in inputs]
    sana, raw, native, wan = map(json.loads, data)
    assert sana["archive_sha256"] == sha256(data[1]).hexdigest()
    assert sana["receiver_sha256"] == sha256(data[2]).hexdigest()
    pair = (Job("shared", 3, ()), Job("shared", 3, ()))
    assert demand(pair, releases(pair), {0: 5}) is None
    assert demand(pair, releases(pair), {1: 5}) is None
    assert demand(pair, releases(pair), {0: 5, 1: 5})["reason"] == "port"
    result = dict(inputs={p.parent.name: sha256(blob).hexdigest() for p, blob in zip(inputs, data, strict=True)},
                  calibration=sana_cases(sana, raw, native), transfer=wan_cases(wan))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
