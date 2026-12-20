"""Combine the striped Wan reader with a resumable request on the same banks."""

import argparse
from dataclasses import replace
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from check_wan_bounded_grants import PAYLOAD_TICKS, SETUP
from wan_port_separated_readiness import PortCalendar, ROOT, Scenario
from wan_striped_ingress import BEAT, GROUPS, StripedCalendar


REPORTS = ROOT / "reports" / "statistics"
STRIPED = REPORTS / "2026-12-20-wan-striped-ingress" / "result.json.gz"
SHARED = REPORTS / "2026-12-20-wan-port-readiness" / "result.json.gz"
WINDOWS = {48: (1888, 2128), 128: (1968, 2128)}
GRID = 16


class BorrowedWriteLane:
    """Reserve foreground and extra writes on the same 32 B/tick writer."""

    def background(self, grants):
        self.grants = grants
        self.payload = tuple((start + SETUP, end) for start, end in grants)
        assert all(not super(BorrowedWriteLane, self).collision(a, b) for a, b in grants)

    def collision(self, start, end):
        return start < end and (super().collision(start, end)
                                or any(start < b and a < end for a, b in self.payload))

    def dispatch_starts(self, time):
        starts = set(super().dispatch_starts(time))
        starts.update(end for _, end in self.grants if end > time)
        return sorted(starts)


    def dispatches(self, done, time):
        first_already = any(done[i] for i, job in enumerate(self.jobs) if job.receiver)
        for after, event in super().dispatches(done, time):
            if first_already or event[2] <= self.first_deadline:
                yield after, event


class SharedWithGrants(BorrowedWriteLane, PortCalendar):
    pass


class StripedWithGrants(BorrowedWriteLane, StripedCalendar):
    def writer(self, tick):
        bank = super().writer(tick)
        if bank is not None:
            return bank
        for start, end in self.payload:
            if start <= tick < end:
                return (tick - start) % GROUPS
        return None


def placements(model, window, chunks):
    release, deadline = window
    candidates = []
    for payload in chunks:
        duration = payload + SETUP
        starts = {release, deadline - duration, *range(release, deadline - duration + 1, GRID)}
        for arrival, end in zip(model.arrivals, model.completions, strict=True):
            starts.update((arrival - duration, end))
        intervals = [(start, start + duration) for start in sorted(starts)
                     if release <= start <= deadline - duration and not model.collision(start, start + duration)]
        candidates.append(intervals)
    return [grants for grants in product(*candidates)
            if all(end <= start for (_, end), (start, _) in zip(grants, grants[1:]))]


def trial(route, scenario, depth, grants, first=float("inf")):
    model = (SharedWithGrants(route, scenario, True, shared=True) if depth == 0
             else StripedWithGrants(route, scenario, True, depth))
    model.background(grants)
    model.first_deadline = first
    result = model.solve()
    if result["feasible"]:
        result["first"] = min(end for _, _, end, (i, _, _), _, _ in result["calendar"] if model.jobs[i].receiver)
        result["joint_finish"] = max(result["finish"], grants[-1][1]) if grants else result["finish"]
        for start, end in grants:
            assert end - start > SETUP
            assert all(end <= a or b <= start for a, b in zip(model.arrivals, model.completions, strict=True))
        if not depth:
            assert all(not model.collision(start, read) for start, read, *_ in result["calendar"])
    model.live.cache_clear()
    if depth:
        model.read_end.cache_clear()
    return dict(grants=grants, **result)


def choose(route, scenario, depth, grants, first=float("inf")):
    summary = []
    best = None
    for intervals in grants:
        row = trial(route, scenario, depth, intervals, first)
        legal = row["feasible"] and row["first"] <= first
        score = (row["finish"], row["first"], row["joint_finish"], row["peak"]) if legal else None
        summary.append({k: row[k] for k in ("grants", "feasible", "states", "first", "finish", "peak", "joint_finish")
                        if k in row})
        if score is not None and (best is None or score < best[0]):
            best = score, row
    return dict(best=None if best is None else best[1], candidates=summary)


def run(route, cadence):
    scenario = Scenario(640, cadence, 16 * 1024, 128)
    old_shared = json.loads(gzip.decompress(SHARED.read_bytes()))
    old_striped = json.loads(gzip.decompress(STRIPED.read_bytes()))
    assert old_shared["capture"] == old_striped["capture"]
    raw = next(c["result"] for c in old_shared["cases"] if
               c["route"] == route and c["scenario"] == vars(scenario) and c["split"] and c["shared"])
    clean = {depth: trial(route, scenario, depth, ()) for depth in (0, 1, 2)}
    for depth, computed in clean.items():
        if depth == 0:
            previous = raw
        elif cadence == 48:
            previous = next(c["result"] for c in old_striped["rows"] if c["route"] == route
                            and c["split"] and c["depth"] == depth)
        else:
            continue
        assert all(computed[k] == previous[k] for k in ("finish", "peak", "feedback_bytes"))
        assert json.dumps(computed["calendar"]) == json.dumps(previous["calendar"])
    geometry = PortCalendar(route, scenario, True, shared=True)
    windows = {key: placements(geometry, WINDOWS[cadence], quanta)
               for key, quanta in (("whole", (PAYLOAD_TICKS,)), ("split", (24, 24)))}
    assert all(windows.values())
    original = choose(route, scenario, 0, windows["whole"])
    first = original["best"]["first"]
    finish = original["best"]["finish"]
    cap = original["best"]["peak"] - 512
    cases = []
    for depth in (0, 1, 2):
        for style in ("whole", "split"):
            reference = original if depth == 0 and style == "whole" else choose(
                route, scenario, depth, windows[style], first)
            winner = reference["best"]
            tight = choose(route, replace(scenario, capacity=cap), depth, windows[style], first)
            protects = tight["best"] is not None and tight["best"]["finish"] <= finish
            cases.append(dict(depth=depth, style=style, reference=reference, reduced_capacity=cap,
                              reduced=tight, protects_reduced=protects))
            print(route, cadence, depth, style, winner and (winner["first"], winner["finish"], winner["peak"]),
                  cap, protects, flush=True)
    return dict(route=route, scenario=vars(scenario), window=WINDOWS[cadence], targets=dict(first=first, finish=finish),
                grids={k: len(v) for k, v in windows.items()}, setup=SETUP, clean=clean, cases=cases,
                sources={p.parent.name: sha256(p.read_bytes()).hexdigest() for p in (SHARED, STRIPED)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=("direct", "winograd"), required=True)
    parser.add_argument("--cadence", choices=WINDOWS, type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.route, args.cadence), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
