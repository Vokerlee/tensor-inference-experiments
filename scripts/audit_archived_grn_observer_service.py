"""Check timed schedules by backward return deadlines and forward issue feasibility."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

from archived_grn_observer_service import AXES, PROTOCOL, TRACES, joined_cases


@lru_cache(maxsize=32768)
def feasible(releases, widths, observed, capacity, return_time, issue, prefix, horizon):
    # A FIFO return of each row must leave enough time to return every later row.
    # Check its last matrix issue against the corresponding backward deadline.
    n = len(releases)
    due = [horizon - (n - i) * return_time for i in range(n)]
    clock = 0
    for row in range(prefix):
        clock = max(clock + issue, releases[row] + issue)
    initial = (frozenset(range(prefix)), 0, 0)
    current = {initial: clock}
    for _ in range(sum(widths) + n - prefix):
        later = {}
        for (loaded, completed, partial), clock in current.items():
            if len(loaded) - completed < capacity:
                for row in set(range(n)) - loaded:
                    key = (loaded | {row}, completed, partial)
                    end = max(clock, releases[row]) + issue
                    if key not in later or end < later[key]:
                        later[key] = end
            if completed in loaded:
                end = max(clock, observed) + issue
                if partial + 1 == widths[completed]:
                    if end > due[completed]:
                        continue
                    key = (loaded, completed + 1, 0)
                else:
                    key = (loaded, completed, partial + 1)
                if key not in later or end < later[key]:
                    later[key] = end
        current = later
    return (frozenset(range(n)), n, 0) in current


def round_service(amount, rate, issue):
    whole, remainder = divmod(amount * issue, rate)
    return whole + bool(remainder)


def timestamps(trace, cap, releases, scalar_rate, read_rate, protocol):
    issue = protocol["issue_ticks"]
    control = protocol["control_ticks"]
    rank_times = {}
    for delta in {0, cap, *(event[1] for event in trace)}:
        rank_times[delta] = round_service(delta * protocol["per_direction_operations"], scalar_rate, issue)
        if read_rate:
            rank_times[delta] += round_service(delta * protocol["per_direction_read_bytes"], read_rate, issue)
    setup_duration = round_service(protocol["per_row_setup_operations"], scalar_rate, issue)
    if read_rate:
        setup_duration += round_service(protocol["per_row_setup_read_bytes"], read_rate, issue)
    eager = max(ready + (len(releases) - i) * (setup_duration + rank_times[cap])
                for i, ready in enumerate(releases)) + control
    init = max(ready + (len(releases) - i) * setup_duration for i, ready in enumerate(releases)) + control
    prefix = [0] * len(releases)
    reveals, clock = [], init
    for index, rank, _, upper in trace:
        delta = rank - prefix[index]
        cost = round_service(delta * protocol["per_direction_operations"], scalar_rate, issue)
        if read_rate:
            cost += round_service(delta * protocol["per_direction_read_bytes"], read_rate, issue)
        clock += cost + control
        prefix[index] = rank
        reveals.append((clock, index, rank, upper))
    return eager, init, reveals


def selected(costs, budget):
    feasible = [(-len(group), sum(costs[index] for index in group))
                for size in range(len(costs) + 1) for group in combinations(range(len(costs)), size)
                if sum(costs[index] for index in group) <= budget]
    negative, _ = min(feasible)
    order = sorted(range(len(costs)), key=lambda index: (costs[index], index))
    result = order[:-negative] if negative else []
    assert len(result) == -negative and sum(costs[i] for i in result) <= budget
    return tuple(1 if i in result else 2 for i in range(len(costs)))


def check(case, setting, record, protocol):
    _, _, _, cap, budget, rows, trace = case
    gap, return_time, capacity, scalar_rate, read_rate = setting
    issue = protocol["issue_ticks"]
    releases = tuple(i * gap for i in range(len(rows)))
    wide = (2,) * len(rows)

    def valid(widths, observed, prefix, horizon):
        return feasible(releases, widths, observed, capacity, return_time, issue, prefix, horizon)

    def verify_finish(horizon, widths, observed, prefix):
        assert valid(widths, observed, prefix, horizon) and not valid(widths, observed, prefix, horizon - 1)

    base = record["wide"]
    verify_finish(base, wide, 0, 0)
    eager, init, reveals = timestamps(trace, cap, releases, scalar_rate, read_rate, protocol)
    guided = reveals[-1][0] if reveals else init
    assert record["eager_barrier"] == eager and record["guided_barrier"] == guided
    eager_widths = selected([row[str(cap)] for row in rows], budget)
    eventual = {index: upper for _, index, _, upper in reveals}
    guided_widths = selected([eventual.get(i, row["0"]) for i, row in enumerate(rows)], budget)
    assert record["full_savings"] == eager_widths.count(1) == guided_widths.count(1)
    for label, width, barrier, prefix in (("eager_unrestricted", eager_widths, eager, 0),
                                          ("guided_unrestricted", guided_widths, guided, 0),
                                          ("eager_prefix", eager_widths, eager, capacity),
                                          ("prefix", guided_widths, guided, capacity)):
        verify_finish(record[label], width, barrier, prefix)
    wait_releases = tuple(max(ready, guided) for ready in releases)
    wait = record["wait"]
    assert feasible(wait_releases, guided_widths, guided, capacity, return_time, issue, 0, wait)
    assert not feasible(wait_releases, guided_widths, guided, capacity, return_time, issue, 0, wait - 1)

    last_safe = record["last_safe"]
    if last_safe is None:
        assert not valid(wide, 0, capacity, base)
    else:
        assert valid(wide, last_safe, capacity, base)
        assert not valid(wide, last_safe + 1, capacity, base)
    if last_safe is not None and init <= last_safe:
        known = [row["0"] for row in rows]
        ranks = [0] * len(releases)
        barrier = init
        for stop, index, rank, upper in reveals:
            if stop <= last_safe:
                known[index], ranks[index], barrier = upper, rank, stop
        guarded = selected(known, budget)
        assert record["guarded_savings"] == guarded.count(1) and record["guarded_queries"] == sum(ranks)
        assert record["guarded_observed"]
        verify_finish(record["guarded"], guarded, barrier, capacity)
    else:
        assert record["guarded"] == base and record["guarded_queries"] == record["guarded_savings"] == 0
        assert not record["guarded_observed"]
    assert record["guarded"] <= base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    report = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    assert report["traces_sha256"] == sha256(TRACES.read_bytes()).hexdigest()
    settings = list(product(*(protocol[axis] for axis in AXES)))
    totals = Counter()
    for source, case in zip(joined_cases(protocol), report["cases"], strict=True):
        assert case["case"] == list(source[:4])
        for setting, record in zip(settings, case["results"], strict=True):
            check(source, setting, record, protocol)
            base = record["wide"]
            for name in ("eager_unrestricted", "guided_unrestricted", "wait", "eager_prefix", "prefix", "guarded"):
                comparison = "wins" if record[name] < base else "ties" if record[name] == base else "loses"
                totals[f"{name}/{comparison}"] += 1
            totals["guard_entered"] += record["guarded_observed"]
            totals["guided_barrier_later_than_eager"] += record["guided_barrier"] > record["eager_barrier"]
    assert totals == report["totals"]
    counts = {"cohort_controls": len(report["cases"]), "service_cases": len(report["cases"]) * len(settings)}
    (directory / "audit.json").write_text(json.dumps({"counts": counts, "totals": totals}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"counts": counts, "totals": totals}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
