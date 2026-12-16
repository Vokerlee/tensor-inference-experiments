"""Check periodic potentials, tight cycles and finite lifted event schedules."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from archived_grn_observer_service import PROTOCOL as TIMED, joined_cases
from archived_grn_periodic_service import PROTOCOL
from audit_archived_grn_observer_service import selected, timestamps


def dependencies(index, stage, raw, result):
    values = [(index - 1, stage, "server")]
    if stage:
        values.append((index, stage - 1, "precedence"))
    if stage == 0:
        values.append((index - raw, 2, "raw_credit"))
    if stage == 2 and result is not None:
        values.append((index - result, 3, "result_credit"))
    return values


@lru_cache(maxsize=None)
def edges(n, raw, result):
    records = {}
    for phase in range(n):
        for stage in range(4):
            for index, src_stage, kind in dependencies(phase, stage, raw, result):
                cycle, source_phase = divmod(index, n)
                key = (4 * source_phase + src_stage, 4 * phase + stage, -cycle)
                assert key not in records
                records[key] = kind
    return records


def chain(source, target, adjacency):
    remaining = [source]
    seen = {source}
    while remaining:
        node = remaining.pop()
        if node == target:
            return True
        for neighbour in adjacency[node] - seen:
            seen.add(neighbour)
            remaining.append(neighbour)
    return False


def check_rate(candidate, services, raw, result):
    n = len(services)
    durations = [value for row in services for value in row]
    graph = edges(n, raw, result)
    rate = Fraction(*candidate["drift"])
    placement = candidate["potential"]
    assert len(placement) == len(durations)
    tight = []
    adjacency = defaultdict(set)
    free = defaultdict(set)
    for (a, b, delay), kind in graph.items():
        bound = durations[a] * rate.denominator - delay * rate.numerator
        slack = placement[b] - placement[a] - bound
        assert slack >= 0
        if not slack:
            tight.append((a, b, kind))
            adjacency[a].add(b)
            if kind in ("server", "precedence"):
                free[a].add(b)
    supported = {kind for a, b, kind in tight if kind.endswith("_credit") and chain(b, a, adjacency)}
    if any(chain(b, a, free) for a, neighbours in list(free.items()) for b in neighbours):
        supported.add("server")
    assert sorted(supported) == candidate["critical"]
    cycle = [tuple(edge) for edge in candidate["cycle"]]
    assert cycle and all(edge in graph for edge in cycle)
    assert all(a[1] == b[0] for a, b in zip(cycle, cycle[1:] + cycle[:1], strict=True))
    period_count = sum(delay for _, _, delay in cycle)
    assert period_count > 0
    assert sum(durations[src] for src, _, _ in cycle) == rate * period_count


def check_drained(candidate, services, raw, result, checkpoints):
    clock = {}
    phases = len(services)
    for index in range(max(checkpoints)):
        for stage in range(4):
            clock[index, stage] = max((clock[p, s] + services[p % phases][s]
                                       for p, s, _ in dependencies(index, stage, raw, result) if p >= 0), default=0)
    observed = [clock[count - 1, 3] + services[(count - 1) % phases][3] for count in checkpoints]
    assert observed == candidate["drained"]


def independently_compiled(protocol):
    timed = json.loads(TIMED.read_bytes())
    issue = timed["issue_ticks"]
    lookup = defaultdict(list)
    for case in joined_cases(timed):
        block, _, tolerance, cap, *_ = case
        if tolerance in protocol["tolerance_divisors"] and cap in protocol["direction_caps"]:
            lookup[block, tolerance, cap].append(case)
    for scope, cases in sorted(lookup.items()):
        for profile in protocol["profiles"]:
            ingress = -(-(protocol["source_bytes_per_cohort"] * issue) // profile["producer_bytes"])
            for link in protocol["return_ticks"]:
                offers = []
                for _, positions, _, cap, budget, rows, trace in cases:
                    eager, initial, acquired = timestamps(trace, cap, (0,) * len(rows), profile["scalar_units"],
                                                          profile["observer_read_bytes"], timed)
                    actual = acquired[-1][0] if acquired else initial
                    heads = selected([row[str(cap)] for row in rows], budget)
                    width = len(positions) * issue + sum(heads) * issue
                    retire = len(positions) * link
                    offers.append({"wide": [ingress, 0, len(positions) * 3 * issue, retire],
                                   "guided": [ingress, actual, width, retire], "eager": [ingress, eager, width, retire]})
                for raw, result in product(protocol["raw_credits"], protocol["result_credits"]):
                    yield [*scope, profile["label"], link, raw, result], offers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    report = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    patterns = [*product(("wide", "guided"), repeat=3), ("eager",) * 3]
    count = 0
    totals = Counter()
    for case, (settings, offers) in zip(report["cases"], independently_compiled(protocol), strict=True):
        assert case["settings"] == settings and case["offers"] == offers
        raw_slots, result_slots = settings[-2:]
        choices = case["choices"]
        drifts, first = [], []
        for choice, pattern in zip(choices, patterns, strict=True):
            assert choice["modes"] == list(pattern)
            service = [menu[mode] for mode, menu in zip(pattern, offers, strict=True)]
            check_rate(choice, service, raw_slots, result_slots)
            check_drained(choice, service, raw_slots, result_slots, protocol["drained_cohorts"])
            drifts.append(Fraction(*choice["drift"]))
            first.append(choice["drained"][1])
            count += 1
        rate_index = min((drifts[i], first[i], i) for i in range(len(choices) - 1))[2]
        short_index = min((first[i], drifts[i], i) for i in range(len(choices) - 1))[2]
        assert rate_index == case["steady"] and short_index == case["short"]
        totals["guided_beats_wide_period"] += drifts[-2] < drifts[0]
        totals["best_beats_wide_period"] += drifts[rate_index] < drifts[0]
        totals["best_uses_mixed_modes"] += len(set(choices[rate_index]["modes"])) > 1
        totals["short_loses_steady"] += drifts[short_index] > drifts[rate_index]
        totals["best_loses_short"] += first[rate_index] > first[short_index]
    assert report["totals"] == totals
    result = {"counts": {"service_cases": len(report["cases"]), "rate_certificates": count}, "totals": totals}
    (target / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
