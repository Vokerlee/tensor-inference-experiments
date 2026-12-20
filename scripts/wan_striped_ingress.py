"""Price a finite gather queue on single-ported activation banks."""

import argparse
from bisect import bisect_right
from dataclasses import replace
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from itertools import product
from pathlib import Path

from wan_port_separated_readiness import PortCalendar, ROOT, Scenario, verify_capture


PRIOR = ROOT / "reports/statistics/2026-12-20-wan-port-readiness/result.json.gz"
GROUPS = 4
WORD = 32
BEAT = GROUPS * WORD


class StripedCalendar(PortCalendar):
    """Stripe every operand over four single-port 32 B/tick groups."""

    def __init__(self, route, scenario, split, depth):
        self.depth = depth
        self.queue = depth * BEAT
        source_budget = replace(scenario, capacity=scenario.capacity - self.queue)
        super().__init__(route, source_budget, split, shared=False)

    def writer(self, tick):
        index = bisect_right(self.arrivals, tick) - 1
        if index >= 0 and tick < self.completions[index]:
            return (tick - self.arrivals[index]) % GROUPS
        return None

    @lru_cache(maxsize=131072)
    def read_end(self, start, beats):
        if not beats or not self.collision(start, start + beats):
            return start + beats
        tick = start
        fetched = [0] * GROUPS
        retired = 0
        while retired < beats:
            writer = self.writer(tick)
            end = min(beats, retired + self.depth)
            for bank, count in enumerate(fetched):
                if bank != writer and count < end:
                    fetched[bank] += 1
            # Emit in the original order once all words of a beat arrived.
            retired = min(fetched)
            tick += 1
        return tick

    def audit_path(self, done, predecessors, states):
        outcome = super().audit_path(done, predecessors, states)
        # One scalar address counter per bank suffices for this placement.
        # Audit a distinct per-bank service-count bound on every read.
        for start, read_end, _, (i, begin, end), _, _ in outcome["calendar"]:
            demand = self.source_read_ticks(self.jobs[i], begin, end)
            for bank in range(GROUPS):
                assert sum(self.writer(t) != bank for t in range(start, read_end)) >= demand
        outcome["peak"] += self.queue
        outcome["calendar"] = [(*event[:4], event[4] + self.queue, event[5]) for event in outcome["calendar"]]
        return outcome


def evaluate(route, scenario, split, depth):
    model = StripedCalendar(route, scenario, split, depth)
    result = model.solve()
    model.live.cache_clear()
    model.read_end.cache_clear()
    return result


def minimum(route, scenario, split, depth, witness):
    # Every old live term is in 512 B words. The new queue is fixed
    # and reserved inside the same arena budget.
    queue = depth * BEAT
    low, high = 1, (witness["peak"] - queue) // 512
    while low < high:
        middle = (low + high) // 2
        test = evaluate(route, replace(scenario, capacity=middle * 512 + queue), split, depth)
        if test["feasible"]:
            high, witness = middle, test
        else:
            low = middle + 1
    assert witness["peak"] == low * 512 + queue
    return witness


def run():
    data = PRIOR.read_bytes()
    prior = json.loads(gzip.decompress(data))
    capture = verify_capture()
    assert capture == prior["capture"]
    rows = []
    scenario = Scenario(640, 48, 16 * 1024, 128)
    for route, split, depth in product(("direct", "winograd"), (False, True), (1, 2)):
        record = [row for row in prior["cases"] if row["route"] == route
                  and row["scenario"] == vars(scenario) and row["split"] == split]
        free = next(row for row in record if not row["shared"])
        full_conflict = next(row for row in record if row["shared"])
        result = evaluate(route, scenario, split, depth)
        assert result["feasible"] and result["finish"] >= free["result"]["finish"]
        floor = minimum(route, scenario, split, depth, result)
        assert floor["peak"] - depth * BEAT >= free["capacity_floor"]["peak"]
        print(route, split, depth, result["finish"], floor["peak"], flush=True)
        rows.append(dict(route=route, split=split, depth=depth, result=result, capacity_floor=floor,
                         full_conflict_ticks=full_conflict["result"]["finish"],
                         independent_ticks=free["result"]["finish"]))
    return dict(capture=capture, scenario=vars(scenario), prior_sha256=sha256(data).hexdigest(),
                groups=GROUPS, word_bytes=WORD, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
