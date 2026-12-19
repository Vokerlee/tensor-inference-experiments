"""Price an independent ordered consumer and its finite staging on frozen SANA graphs."""

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

import residual_k_service_calendar
from residual_k_service_calendar import BANK_WORD, CONTEXT_ROWS, PRIORITIES, Calendar, Projection, Shape


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "statistics"
TIMED = REPORTS / "2026-12-20-residual-k-service-calendar" / "result.json"
INPUT = REPORTS / "2026-12-20-residual-k-span-feedback" / "result.json"
CAPACITY = 2 * 1024**2
MAX_TICKS = 4096


class ConsumerCalendar(Calendar):
    def __init__(self, dma, result, rhs, quota):
        super().__init__(dma, result, rhs)
        self.rates["consumer"] = 1
        self.quota = quota
        self.slots = []

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        events = sorted(
            event for acquire, release in self.slots
            for event in [(started[acquire], 1), (finished[release], -1)]
        )
        live = peak = 0
        for _, change in events:
            live += change
            peak = max(peak, live)
            assert 0 <= live <= self.quota
        assert live == 0
        self.peak_slots = peak


class ConsumingProjection(Projection):
    def __init__(self, shape, plan, calendar, ticks, shared):
        super().__init__(shape, plan, calendar)
        self.consumers = []
        self.ticks = ticks
        self.shared = shared

    def drain(self, row, backing):
        assert row == len(self.consumers)
        source = super().drain(row, backing)
        quota = self.cal.quota
        if row >= quota:
            self.cal.tasks[source][3].append(self.consumers[row - quota])
        ready = self.retired_rows[row]
        if self.shared:
            row_bytes = self.shape.panels * BANK_WORD
            stored = self.cal.add("result", row_bytes, "consumer_write", ready)
            ready = self.cal.add("result", row_bytes, "consumer_read", stored)
        previous = self.consumers[-1] if self.consumers else None
        consumer = self.cal.add("consumer", 0, "dependent_compute", ready, previous, ticks=self.ticks)
        self.cal.slots.append((source, consumer))
        self.consumers.append(consumer)


def envelope(arrivals):
    """Integer upper hull of arrival + remaining_rows * consumer_ticks."""
    lines = []
    starts = []
    for slope, arrival in enumerate(reversed(arrivals), start=1):
        while lines:
            old_slope, old_arrival = lines[-1]
            difference = slope - old_slope
            start = -((arrival - old_arrival) // difference)
            if start > starts[-1]:
                break
            starts.pop()
            lines.pop()
        if not lines:
            start = 0
        starts.append(start)
        lines.append((slope, arrival))
    return starts, lines


def completion(hull, ticks):
    starts, lines = hull
    slope, arrival = lines[bisect_right(starts, ticks) - 1]
    return arrival + slope * ticks


def ordered_finish(arrivals, ticks):
    finish = 0
    for arrival in arrivals:
        finish = max(finish, arrival) + ticks
    return finish


def validate_inventory(cal, comparison):
    old_bytes = Counter(comparison["bytes"])
    current = Counter(cal.bytes)
    for added in ("consumer_write", "consumer_read", "dependent_compute"):
        current.pop(added, None)
    assert current == old_bytes


def baseline_calendar(shape, plan, comparison, profile):
    cal = Calendar(profile["dma_B_per_tick"], profile["result_B_per_tick"], profile["rhs_B_per_tick"])
    projection = Projection(shape, plan, cal)
    projection.build()
    validate_inventory(cal, comparison)
    assert len(cal.tasks) == comparison["tasks"]
    results = {}
    for archived in comparison["schedules"]:
        replayed = cal.simulate(archived["policy"], capture_rows=True)
        rows = replayed.pop("row_ticks")
        assert replayed == archived
        assert len(rows) == shape.rows
        assert [projection.retired_rows[i] for i in range(shape.rows)] == sorted(projection.retired_rows.values())
        hull = envelope(rows)
        for ticks in (0, 1, shape.panels, 81, 127, 513, 1024, MAX_TICKS):
            assert completion(hull, ticks) == ordered_finish(rows, ticks)
        results[archived["policy"]] = rows
    return results


def profile_frontier(arrivals, shape):
    hulls = {label: envelope(rows) for label, rows in arrivals.items()}

    def choose(ticks):
        best = min((completion(hull, ticks), order, policy) for (order, policy), hull in hulls.items())
        return best[1]

    intervals = []
    for order, group in groupby(range(MAX_TICKS + 1), choose):
        ticks = list(group)
        intervals.append(dict(first=ticks[0], last=ticks[-1], winner=order))

    sample_ticks = {0, shape.panels, shape.panels**2, 1024, MAX_TICKS}
    if len(intervals) > 1:
        sample_ticks.update(interval["first"] + offset for interval in intervals[1:] for offset in (-1, 0, 1))
    sampled = []
    for ticks in sorted(sample_ticks):
        winners = {}
        for order, policy in hulls:
            value = (completion(hulls[order, policy], ticks), policy)
            winners[order] = min(winners.get(order, value), value)
        sampled.append(dict(ticks=ticks, cheapest=winners))
    return intervals, sampled


def finite_stage(shape, plan, comparison, profile, ticks, quota, shared):
    cal = ConsumerCalendar(profile["dma_B_per_tick"], profile["result_B_per_tick"],
                           profile["rhs_B_per_tick"], quota)
    projection = ConsumingProjection(shape, plan, cal, ticks, shared)
    projection.build()
    validate_inventory(cal, comparison)
    if shared:
        assert cal.bytes["consumer_read"] == cal.bytes["consumer_write"] == shape.output
    assert len(projection.consumers) == shape.rows
    candidates = []
    for policy in PRIORITIES:
        row = cal.simulate(policy)
        candidates.append(dict(**row, peak_slots=cal.peak_slots))
    best = min(candidates, key=lambda row: (row["finish"], row["policy"]))
    return dict(order=plan["order"], **best)


def controls():
    checked = 0
    for arrivals in ((0,), (10, 0, 20), (10, 10, 10), (4, 10, 17), (8, 3, 5, 11)):
        hull = envelope(arrivals)
        for ticks in range(50):
            assert completion(hull, ticks) == ordered_finish(arrivals, ticks)
            checked += 1
    return checked


def run():
    old_payload = TIMED.read_bytes()
    original = json.loads(old_payload)
    input_payload = INPUT.read_bytes()
    assert original["parent_sha256"] == sha256(input_payload).hexdigest()
    source = json.loads(input_payload)
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == CONTEXT_ROWS and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    plans = {plan["order"]: plan for plan in original["plans"]}
    profiles = []
    for profile in original["results"]:
        comparisons = {item["order"]: item for item in profile["comparison"]}
        arrivals = {
            (order, policy): rows
            for order, plan in plans.items()
            for policy, rows in baseline_calendar(shape, plan, comparisons[order], profile).items()
        }
        intervals, sampled = profile_frontier(arrivals, shape)
        # Test a single-GEMM issue scale and the far side of the first observed
        # crossing. Every choice is compared to all three upstream layouts.
        probe = {shape.panels**2}
        if len(intervals) > 1:
            probe.add(min(MAX_TICKS, intervals[1]["first"] + max(1, shape.panels**2)))
        limited = []
        for ticks in sorted(probe):
            quotas = (2, 4, 8, 16, 32, 64, 96, 128) if ticks != shape.panels**2 else (2, 128)
            for quota in quotas:
                for shared in (False, True):
                    staging_bytes = quota * shape.panels * BANK_WORD
                    assert all(p["result_bytes"] + staging_bytes <= CAPACITY for p in plans.values())
                    cases = [finite_stage(shape, plan, comparisons[order], profile, ticks, quota, shared)
                             for order, plan in plans.items()]
                    limited.append(dict(ticks=ticks, slots=quota, staging_bytes=staging_bytes, shared=shared,
                                        choices=cases))
        profiles.append(dict(ports=profile["ports"], intervals=intervals, sampled=sampled, finite=limited,
                             arrivals={f"{order}/{policy}": rows for (order, policy), rows in arrivals.items()}))
    return dict(status="complete", controls=controls(), profiles=profiles,
                sha256=dict(parent=sha256(old_payload).hexdigest(), input=sha256(input_payload).hexdigest(),
                            source=sha256(Path(__file__).read_bytes()).hexdigest(),
                            calendar=sha256(Path(residual_k_service_calendar.__file__).read_bytes()).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))
    for profile in result["profiles"]:
        print(profile["ports"], profile["intervals"], flush=True)


if __name__ == "__main__":
    main()
