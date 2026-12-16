"""Charge archived selective observation against a timed wide fallback."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from archived_grn_selective_directions import affordable, divide_up, load_reports


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/archived-grn-observer-service-20261216/protocol.json"
TRACES = ROOT / "reports/statistics/2026-12-16-archived-grn-selective-directions/evidence.zip"
AXES = ("source_gaps_ticks", "return_ticks", "private_tail_credits", "scalar_operations_per_issue",
        "observer_read_bytes_per_issue")


def joined_cases(protocol):
    reports = load_reports()
    with ZipFile(TRACES) as evidence:
        tracing = json.loads(gzip.decompress(evidence.read("summary.json.gz")))
    layers = {directional["block"]: (spectral, directional)
              for spectral, directional in zip(reports["spectral"]["layers"], reports["directions"]["layers"], strict=True)}
    positions = defaultdict(list)
    for case in tracing["cases"]:
        block, divisor, cap = (case[field] for field in ("block", "k", "rank"))
        if case["scale"] != "coordinate1" or divisor not in protocol["cohort_tolerance_divisors"] or cap not in protocol["direction_caps"]:
            continue
        cohort = case["positions"]
        if cohort not in positions[block]:
            positions[block].append(cohort)
        start = sum(len(group) for group in positions[block][:positions[block].index(cohort)])
        indices = slice(start, start + len(cohort))
        spectral, directional = layers[block]
        budget = sum(row["lower_reference"]["1"] for row in spectral["rows"][indices]) // divisor**2
        rows = [row["int16_frame"] for row in directional["rows"][indices]]
        trace = case["policies"]["certificate_guided"]["trace"]
        assert case["savings"] == len(affordable([row[str(cap)] for row in rows], budget))
        yield block, cohort, divisor, cap, budget, rows, trace


def layout(heads):
    return tuple((i, j == count - 1) for i, count in enumerate(heads) for j in range(count))


def prime(releases, n, issue):
    time = 0
    for release in releases[:n]:
        time = max(time, release) + issue
    return (1 << n) - 1, time


def add_point(frontier, point):
    issue, link = point
    if any(t <= issue and l <= link for t, l in frontier):
        return
    frontier[:] = [(t, l) for t, l in frontier if t < issue or l < link]
    frontier.append(point)


@lru_cache(maxsize=16384)
def completion(releases, heads, barrier, credit, link_service, issue, prefix):
    queue = layout(heads)
    mask, start = prime(releases, prefix, issue)
    states = {(mask, 0): [(start, 0)]}
    for _ in range(len(queue) + len(heads) - prefix):
        advanced = defaultdict(list)
        for (loaded, at), frontier in states.items():
            row, last = queue[at] if at < len(queue) else (len(heads), False)
            if loaded.bit_count() - row < credit:
                for i, ready in enumerate(releases):
                    if not (loaded & (1 << i)):
                        for t, link in frontier:
                            add_point(advanced[loaded | (1 << i), at], (max(ready, t) + issue, link))
            if row < len(heads) and loaded & (1 << row):
                for t, link in frontier:
                    end = max(t, barrier) + issue
                    add_point(advanced[loaded, at + 1], (end, max(link, end) + link_service if last else link))
        states = advanced
    return min(link for _, link in states[((1 << len(heads)) - 1, len(queue))])


def deadline(releases, credit, link, issue, base):
    wide = (2,) * len(releases)
    if completion(releases, wide, 0, credit, link, issue, credit) > base:
        return None
    lo, hi = 0, base + 1
    while lo + 1 < hi:
        test = (lo + hi) // 2
        value = completion(releases, wide, test, credit, link, issue, credit)
        if value <= base:
            lo = test
        else:
            hi = test
    return lo


def observation_times(releases, trace, cap, rate, bandwidth, protocol):
    issue, controller = protocol["issue_ticks"], protocol["control_ticks"]

    def service(operations, size):
        return divide_up(operations * issue, rate) + (divide_up(size * issue, bandwidth) if bandwidth else 0)

    setup = service(protocol["per_row_setup_operations"], protocol["per_row_setup_read_bytes"])

    def directions(count):
        return service(count * protocol["per_direction_operations"], count * protocol["per_direction_read_bytes"])

    eager, prework = 0, 0
    for ready in releases:
        eager = max(eager, ready) + setup + directions(cap)
        prework = max(prework, ready) + setup
    current = [0] * len(releases)
    steps = []
    stop = prework + controller
    for row, rank, _, upper in trace:
        stop += directions(rank - current[row]) + controller
        current[row] = rank
        steps.append((stop, row, rank, upper))
    return eager + controller, prework + controller, steps


def heads(rows, selected):
    return tuple(1 if i in selected else 2 for i in range(len(rows)))


def compare(case, setting, protocol):
    _, _, _, cap, budget, rows, trace = case
    gap, link, credit, rate, bandwidth = setting
    issue = protocol["issue_ticks"]
    releases = tuple(i * gap for i in range(len(rows)))
    wide = (2,) * len(rows)
    base = completion(releases, wide, 0, credit, link, issue, 0)
    eager, post_setup, steps = observation_times(releases, trace, cap, rate, bandwidth, protocol)
    observe = steps[-1][0] if steps else post_setup
    final = affordable([row[str(cap)] for row in rows], budget)
    eager_plan = heads(rows, final)
    observed_upper = [row["0"] for row in rows]
    for _, row, _, bound in steps:
        observed_upper[row] = bound
    guided_plan = heads(rows, affordable(observed_upper, budget))
    assert eager_plan.count(1) == guided_plan.count(1)

    def finish(narrow, time, prefix):
        return completion(releases, narrow, time, credit, link, issue, prefix)

    delayed = tuple(max(ready, observe) for ready in releases)
    result = {"wide": base, "eager_unrestricted": finish(eager_plan, eager, 0),
              "guided_unrestricted": finish(guided_plan, observe, 0),
              "wait": completion(delayed, guided_plan, observe, credit, link, issue, 0),
              "eager_prefix": finish(eager_plan, eager, credit), "prefix": finish(guided_plan, observe, credit),
              "guarded": base, "guarded_savings": 0,
              "guarded_queries": 0, "full_savings": len(final), "guarded_observed": False,
              "eager_barrier": eager, "guided_barrier": observe}
    last_safe = deadline(releases, credit, link, issue, base)
    result["last_safe"] = last_safe
    if last_safe is not None and post_setup <= last_safe:
        upper = [row["0"] for row in rows]
        ranks = [0] * len(rows)
        barrier = post_setup
        for stop, row, rank, bound in steps:
            if stop > last_safe:
                break
            upper[row], ranks[row], barrier = bound, rank, stop
        bounded = affordable(upper, budget)
        result.update(guarded=finish(heads(rows, bounded), barrier, credit), guarded_savings=len(bounded),
                      guarded_queries=sum(ranks), guarded_observed=True)
    assert result["guarded"] <= base
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    totals = Counter()
    cases = []
    for case in joined_cases(protocol):
        results = []
        for setting in product(*(protocol[axis] for axis in AXES)):
            trace = compare(case, setting, protocol)
            for name in ("eager_unrestricted", "guided_unrestricted", "wait", "eager_prefix", "prefix", "guarded"):
                winner = "wins" if trace[name] < trace["wide"] else "ties" if trace[name] == trace["wide"] else "loses"
                totals[f"{name}/{winner}"] += 1
            totals["guard_entered"] += trace["guarded_observed"]
            totals["guided_barrier_later_than_eager"] += trace["guided_barrier"] > trace["eager_barrier"]
            results.append(trace)
        cases.append({"case": list(case[:4]), "results": results})
    target.mkdir(parents=True, exist_ok=False)
    output = {"protocol_sha256": sha256(raw).hexdigest(), "traces_sha256": sha256(TRACES.read_bytes()).hexdigest(),
              "cases": cases, "totals": totals}
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(output, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"cases": len(cases), "totals": totals}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
