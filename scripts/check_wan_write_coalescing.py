"""Compare read-side gathering with brief, bank-parallel source writes."""

import argparse
from bisect import bisect_right
from dataclasses import replace
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from check_wan_gather_grants import STRIPED
from wan_port_separated_readiness import ROOT, PortCalendar, Scenario, verify_capture
from wan_striped_ingress import BEAT, GROUPS, WORD


PROFILES = ((1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (4, 0), (4, 1))
ARENA = 16 * 1024
RECEIVER_CAPS = {
    "direct": (6656, 6720, 6784, 6912),
    "winograd": (14336, 14464, 14592, 15872, ARENA),
}
ARCHIVE = ROOT / "reports/statistics/2026-12-20-wan-port-readiness/result.json.gz"


class CoalescedCalendar(PortCalendar):
    """Combine adjacent ingress words and write each to its original bank."""

    def __init__(self, route, scenario, split, bundle, depth, deadlines):
        self.depth = depth
        self.bundle = bundle
        self.write_bytes = bundle * WORD if bundle > 1 else 0
        self.buffer = depth * BEAT + self.write_bytes
        self.deadlines = deadlines
        super().__init__(route, replace(scenario, capacity=scenario.capacity - self.buffer),
                         split, shared=False)
        self.writes = self.write_calendar()

    def write_calendar(self):
        writes = {}
        for start, end in zip(self.arrivals, self.completions, strict=True):
            for offset in range(0, end - start, self.bundle):
                flush = start + offset + self.bundle - 1
                banks = [(offset + word) % GROUPS for word in range(self.bundle)]
                assert len(set(banks)) == self.bundle and flush < end and flush not in writes
                # A word is buffered from its original intake until this tick.
                assert all(start + offset + word <= flush for word in range(self.bundle))
                writes[flush] = sum(1 << bank for bank in banks)
        assert sum(mask.bit_count() for mask in writes.values()) == sum(
            end - start for start, end in zip(self.arrivals, self.completions, strict=True))
        return writes

    @lru_cache(maxsize=131072)
    def read_end(self, start, beats):
        if not beats or not self.collision(start, start + beats):
            return start + beats
        tick = start
        fetched = [0] * GROUPS
        retired = 0
        while retired < beats:
            busy = self.writes.get(tick, 0)
            if self.depth:
                end = min(beats, retired + self.depth)
                for bank, count in enumerate(fetched):
                    if not (busy & (1 << bank)) and count < end:
                        fetched[bank] += 1
                retired = min(fetched)
            elif not busy:
                retired += 1
            tick += 1
        return tick

    def dispatches(self, done, time):
        first_already = any(done[i] for i, job in enumerate(self.jobs) if job.receiver)
        for after, event in super().dispatches(done, time):
            if event[2] <= self.deadlines[1] and (first_already or event[2] <= self.deadlines[0]):
                yield after, event

    def audit_path(self, done, predecessors, states):
        outcome = super().audit_path(done, predecessors, states)
        first = min(end for _, _, end, (i, _, _), _, _ in outcome["calendar"] if self.jobs[i].receiver)
        assert first <= self.deadlines[0] and outcome["finish"] <= self.deadlines[1]
        for start, end, _, (i, begin, limit), _, _ in outcome["calendar"]:
            demand = self.source_read_ticks(self.jobs[i], begin, limit)
            if not self.depth:
                assert sum(tick not in self.writes for tick in range(start, end)) == demand
            for bank in range(GROUPS):
                writable = sum(bool(self.writes.get(tick, 0) & (1 << bank)) for tick in range(start, end))
                assert writable + demand <= end - start
        outcome["first"] = first
        outcome["peak"] += self.buffer
        outcome["calendar"] = [(*event[:4], event[4] + self.buffer, event[5]) for event in outcome["calendar"]]
        return outcome


def evaluate(route, scenario, split, bundle, depth, deadlines):
    model = CoalescedCalendar(route, scenario, split, bundle, depth, deadlines)
    result = model.solve()
    model.live.cache_clear()
    model.read_end.cache_clear()
    return dict(bundle=bundle, depth=depth, write_bytes=model.write_bytes,
                staging_bytes=model.buffer, split=split, **result)


def output_pair(route, row):
    model = PortCalendar(route, Scenario(640, 48, ARENA, 128), True, shared=False)
    first = min(end for _, _, end, (i, _, _), _, _ in row["calendar"] if model.jobs[i].receiver)
    return first, row["finish"]


def run():
    striped_bytes, archive_bytes = STRIPED.read_bytes(), ARCHIVE.read_bytes()
    striped = json.loads(gzip.decompress(striped_bytes))
    prior = json.loads(gzip.decompress(archive_bytes))
    capture = verify_capture()
    assert capture == prior["capture"] == striped["capture"]
    rows = []
    scenario = Scenario(640, 48, ARENA, 128)
    unbounded = (float("inf"),) * 2
    for route, separation in product(("direct", "winograd"), (48, 128)):
        sample = replace(scenario, separation=separation)
        independent = next(row["result"] for row in prior["cases"]
                           if row["route"] == route and row["scenario"] == vars(sample)
                           and row["split"] and not row["shared"])
        control = output_pair(route, independent)
        queue_reference = next(row["capacity_floor"] for row in striped["rows"]
                               if row["route"] == route and row["split"]
                               and row["depth"] == (2 if route == "winograd" else 1))
        queue_contract = output_pair(route, queue_reference)
        for bundle, depth in PROFILES:
            ordinary = [evaluate(route, sample, split, bundle, depth, unbounded)
                        for split in (False, True)]
            if separation == 48 and bundle == 1 and depth:
                for plan in ordinary:
                    ref = next(row["result"] for row in striped["rows"]
                               if row["route"] == route and row["split"] == plan["split"]
                               and row["depth"] == depth)
                    assert (plan["finish"], plan["peak"], plan["feedback_bytes"]) == (
                            ref["finish"], ref["peak"], ref["feedback_bytes"])
            trials = {}
            if separation == 48:
                for cap in RECEIVER_CAPS[route]:
                    limited = replace(sample, capacity=cap)
                    trials[cap] = {
                        name: [evaluate(route, limited, split, bundle, depth, deadlines)
                               for split in (False, True)]
                        for name, deadlines in (("independent", control), ("queue", queue_contract))
                    }
            rows.append(dict(route=route, separation=separation, independent=control, ordinary=ordinary,
                             queue_reference=queue_contract, queue_reference_peak=queue_reference["peak"],
                             protected=trials))
    return dict(striped_sha256=sha256(striped_bytes).hexdigest(),
                archive_sha256=sha256(archive_bytes).hexdigest(), capture=capture, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
