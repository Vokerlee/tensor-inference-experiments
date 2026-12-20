"""Check a frozen Wan deadline with fixed ingress and movable shared-bank reads."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

from wan_port_separated_readiness import ROOT, PortCalendar, Scenario, verify_capture
from wan_striped_ingress import evaluate as striped
from wan_subframe_last_read import PARTS, RESULT_PORT


PRIOR = ROOT / "reports/statistics/2026-12-20-wan-striped-ingress/result.json.gz"
DEADLINE = 3394
CAPACITY = 14 * 1024 + 256


def solve(scenario, horizon, route, mode):
    model = PortCalendar(route, scenario, split=True, shared=True)
    occupied = [False] * (horizon + 1)
    for first, last in zip(model.arrivals, model.completions, strict=True):
        for tick in range(first, min(last, horizon + 1)):
            occupied[tick] = True
    service = [tick for tick in range(horizon) if not occupied[tick]]
    service_set = set(service)
    stats = Counter()

    @lru_cache(maxsize=None)
    def read_at(first, count):
        if count == 0:
            return first, first
        position = bisect_left(service, first)
        last = position + count - 1
        while last < len(service):
            if mode == "pausable" or service[last] - service[position] == count - 1:
                return service[position], service[last] + 1
            position += 1
            last += 1
        return None

    initial = (0,) * len(model.jobs)
    buckets = [dict() for _ in range(sum(model.sizes) + 1)]
    buckets[0][initial] = 0
    path = {}
    for states in buckets:
        for done, now in states.items():
            stats["states"] += 1
            for i, job in enumerate(model.jobs):
                begin, length = done[i], model.sizes[i]
                if begin == length or any(done[j] != model.sizes[j] for j in job.parents):
                    continue
                for end in range(begin + 1, length + 1):
                    stats["actions"] += 1
                    ready = max((model.completions[frame * PARTS + end - 1] for frame in job.frames), default=0)
                    read = model.source_read_ticks(job, begin, end)
                    slot = read_at(max(ready, now), read)
                    if slot is None:
                        stats["service_exclusions"] += 1
                        continue
                    start, read_end = slot
                    reuse = any(model.jobs[p].bytes_out >= job.bytes_out and
                                all(j == i or done[j] for j in model.children[p]) for p in job.parents)
                    reservation = job.bytes_out if not begin and not reuse else 0
                    feedback = job.bytes_out * (1 + bool(begin))
                    if not begin:
                        feedback += sum(model.jobs[p].bytes_out for p in job.parents)
                    finish = read_end + job.math_ticks * (end - begin) // length + feedback // RESULT_PORT
                    if finish > horizon:
                        stats["deadline_exclusions"] += 1
                        continue
                    peak = model.live(bisect_right(model.arrivals, finish), done) + reservation
                    if peak > scenario.capacity:
                        stats["capacity_exclusions"] += 1
                        continue
                    after = done[:i] + (end,) + done[i + 1:]
                    target = buckets[sum(after)]
                    if finish < target.get(after, horizon + 1):
                        target[after] = finish
                        path[after] = done, (job.name, begin, end, start, read_end, finish, peak, read)
    state = model.sizes
    outcome = dict(stats=dict(stats), finish=buckets[-1].get(state))
    if outcome["finish"] is not None:
        witness = []
        while state != initial:
            state, event = path[state]
            witness.append(event)
        witness.reverse()
        for _, _, _, start, read_end, _, _, read in witness:
            assert sum(tick in service_set for tick in range(start, read_end)) == read
        assert outcome["finish"] >= model.completions[-1]
        outcome["witness"] = witness
        outcome["peak"] = max(event[6] for event in witness)
    model.live.cache_clear()
    return outcome


def run():
    data = PRIOR.read_bytes()
    prior = json.loads(gzip.decompress(data))
    capture = verify_capture()
    assert capture == prior["capture"]
    base = Scenario(**prior["scenario"])
    archived = next(row for row in prior["rows"] if row["route"] == "winograd" and row["split"] and row["depth"] == 2)
    control = solve(base, archived["full_conflict_ticks"], "winograd", "contiguous")
    assert control["finish"] == archived["full_conflict_ticks"]
    scenarios = {"wan_pair": ("winograd", replace(base, capacity=CAPACITY), DEADLINE),
                 "one_frame_control": ("direct", replace(base, capacity=6656), 3408)}
    results = {}
    for key, (route, scenario, horizon) in scenarios.items():
        uninterrupted = solve(scenario, horizon, route, "contiguous")
        pausable = solve(scenario, horizon, route, "pausable")
        assert uninterrupted["finish"] is None or pausable["finish"] <= uninterrupted["finish"]
        record = dict(route=route, scenario=vars(scenario), deadline=horizon, contiguous=uninterrupted, pausable=pausable)
        if pausable["finish"] is None:
            paid = striped(route, scenario, True, 2)
            if key == "wan_pair":
                assert paid["finish"] == archived["capacity_floor"]["finish"]
                assert paid["peak"] == archived["capacity_floor"]["peak"]
            record["striped"] = paid
        results[key] = record
    return dict(predecessor_sha256=sha256(data).hexdigest(), control=control, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
