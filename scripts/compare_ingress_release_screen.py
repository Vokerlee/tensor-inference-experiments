"""Check an ingress-cut storage bound against archived and exact joint schedules."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

from ingress_release_screen import Arrival, Group, first_incompatible_cut, minimum_cut
from wan_subframe_last_read import CHUNK, FRAMES, INPUT_PORT, PARTS, ROOT, SCRATCH, Scenario, arrivals, graph


ARCHIVE = ROOT / "reports/statistics/2026-12-20-wan-subframe-last-read/result.json"


def wan_cut(route, config):
    jobs = graph(route, atomic=False)
    times = arrivals(config)
    intake_ticks = CHUNK // INPUT_PORT
    groups = []
    for job in jobs:
        if job.frames:
            ticks = job.math_ticks // PARTS + len(job.frames) * CHUNK // config.read
            steps = tuple((times[max(job.frames) * PARTS + part] + intake_ticks, ticks)
                          for part in range(PARTS))
        else:
            steps = ((0, job.math_ticks),)
        groups.append(Group(job.name, steps, job.parents, job.bytes_out))
    incoming = tuple(
        Arrival(times[frame * PARTS + part], CHUNK,
                tuple((i, part + 1) for i, job in enumerate(jobs) if frame in job.frames))
        for frame in range(FRAMES) for part in range(PARTS)
    )
    unavailable = tuple((t, t + intake_ticks) for t in times)
    cuts = [minimum_cut(groups, incoming, t, SCRATCH, unavailable) for t in times]
    return cuts


def archived():
    original = json.loads(ARCHIVE.read_bytes())
    cases = []
    for entry in original["results"]:
        route = entry["route"]
        config = Scenario(**entry["scenario"])
        cuts = wan_cut(route, config)
        reference = next(row for row in entry["comparison"]
                         if row["split"] and row["feedback"] and not row["programs"])
        strongest = max(cuts, key=lambda x: x["lower_bytes"])
        if reference["feasible"]:
            assert strongest["lower_bytes"] <= reference["peak"]
        excluded = strongest["lower_bytes"] > config.capacity
        assert not excluded or not reference["feasible"]
        cases.append(dict(route=route, scenario=entry["scenario"], cuts=cuts, strongest=strongest,
                          excluded=excluded, exact_feasible=reference["feasible"],
                          exact_peak=reference.get("peak")))
    return cases


def fixture(preparation):
    # A and B arrive together. C arrives for the shared B/C consumer.
    # A needs a separate three-tick read. Preparation and read of A
    # must both precede the shared consumer's release in a legal plan.
    tasks = (
        Group("read-A", ((0, 3),)),
        Group("prepare-B", ((0, preparation),)),
        Group("shared-B-C", ((4, 3),), (1,)),
        Group("read-D", ((7, 1),)),
    )
    entries = (
        Arrival(0, 4, ((0, 1),)),
        Arrival(0, 4, ((1, 1), (2, 1))),
        Arrival(4, 4, ((2, 1),)),
        Arrival(7, 4, ((3, 1),)),
    )
    return tasks, entries


def exhaustive(tasks, entries, capacity):
    """Independently schedule the one-port fixture with fixed eager arrivals."""
    arrivals_at = {item.tick for item in entries}
    requests = [set(reader for reader, _ in item.readers) for item in entries]

    def live_bytes(tick, done):
        return sum(item.size for item, readers in zip(entries, requests, strict=True)
                   if item.tick <= tick and not readers <= done)

    @lru_cache(maxsize=None)
    def visit(tick, done):
        if live_bytes(tick, done) > capacity:
            return None
        if len(done) == len(tasks):
            return ()
        if tick == 16:
            return None
        best = visit(tick + 1, done)
        for i, job in enumerate(tasks):
            ready, duration = job.steps[0]
            finish = tick + duration
            if (i in done or tick < ready or finish > 16 or not set(job.parents) <= done
                    or any(live_bytes(t, done) > capacity for t in arrivals_at if tick < t < finish)):
                continue
            after = visit(finish, done | {i})
            if after is not None:
                candidate = ((job.name, tick, finish), *after)
                if best is None or candidate[-1][2] < best[-1][2]:
                    best = candidate
        return best

    witness = visit(0, frozenset())
    visited = visit.cache_info().currsize
    visit.cache_clear()
    return dict(witness=witness, states=visited)


def independent():
    result = []
    for prep in (1, 3):
        tasks, entries = fixture(prep)
        for cap in (7, 8, 12):
            cuts = [minimum_cut(tasks, entries, tick, 0, capacity=cap) for tick in (0, 4, 7)]
            excluded = max(c["lower_bytes"] for c in cuts) > cap
            incompatible = first_incompatible_cut(cuts, len(tasks))
            exact = exhaustive(tasks, entries, cap)
            assert not excluded or incompatible is not None
            assert incompatible is None or exact["witness"] is None
            result.append(dict(preparation=prep, capacity=cap, cuts=cuts, excluded=excluded,
                               first_incompatible_cut=incompatible, exact=exact))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    saved = dict(status="complete", archived=archived(), independent=independent())
    for row in saved["archived"]:
        print(row["route"], row["scenario"], row["strongest"]["lower_bytes"], row["exact_feasible"])
    for row in saved["independent"]:
        print(row["preparation"], row["capacity"], row["excluded"], row["exact"]["witness"])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(saved, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
