"""Synthesize a timed four-tile precision pattern from admissible prefixes."""

import argparse
from fractions import Fraction
import gzip
from heapq import heappop, heappush
import json
from pathlib import Path

from conv_credit_cycle_bound import encode, solve
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_receiver_schedule import PROTOCOL as SCHEDULE_PROTOCOL
from conv_receiver_schedule import ROOT, compile_program, frozen, inputs, plan
from conv_supported_release_service import plane_order


PROTOCOL = ROOT / "data/conv-timed-mask-search-20261216/protocol.json"


def cases():
    search = json.loads(PROTOCOL.read_bytes())
    frozen(SCHEDULE_PROTOCOL.relative_to(ROOT), search["schedule_protocol_sha256"])
    spec, link, rates, cohorts = inputs()
    for label, family, rate, scope, mode, policy in search["settings"]:
        setup = dict(cohort=(label, family), rate=rates[rate], result_bytes=search["result_bytes"],
                     receiver=scope, mode=mode, policy=policy)
        yield setup, cohorts[label, family], spec, link, search


def timed_packets(durations, rate, ticks):
    """Retain the intra-tile converter, feed and matrix chain only."""
    latency, interval, slots, issue, _, _ = rate
    matrix = 0
    launch = feed = None
    commits = []
    for count in durations:
        if count == 1:
            serial = None if launch is None else launch + interval
            credit = commits[-slots] if len(commits) >= slots else None
            launch = max((candidate for candidate in (serial, credit) if candidate is not None), default=None)
            ready = [matrix]
            if commits:
                ready.append(commits[-1])
            if launch is not None:
                ready.append(launch + latency)
            commits.append(max(ready))
        for _ in range(count):
            ready = [stamp for stamp in (feed, commits[-1] if commits else None) if stamp is not None]
            if ready:
                feed = max(ready) + ticks
                matrix = max(matrix, feed)
            matrix += issue
    return matrix


def tile_options(setup, group, spec):
    mode, policy, scope = (setup[key] for key in ("mode", "policy", "receiver"))
    path = "im2col" if mode == "direct" else "winograd"
    options = []
    for row in group:
        choices = {}
        for prefix, stage in enumerate(row[path]["stages"]):
            error = stage[scope][2 if policy == "realized" else 1]
            if error * spec["tolerance_denominator"] > row["amplitude"]:
                continue
            formatted, _ = plan(row, scope, mode, policy, spec["tolerance_denominator"], prefix)
            (packet_plan,) = formatted["plans"].values()
            durations = packet_plan["duration"]
            if mode != "direct":
                durations = [durations[j] for j in plane_order("site_first")]
            choices[prefix] = timed_packets(durations, setup["rate"], spec["token_ticks"])
        options.append(choices)
    return options


def prefix_size(prefix):
    return prefix


def suffix_tables(options, size=prefix_size):
    """Minimize the sum of local chain floors at each remaining narrow count."""
    tables = [{0: (0, ())}]
    for choices in reversed(options):
        best = {}
        for prefix, floor in choices.items():
            for n, (cost, path) in tables[-1].items():
                label = n + size(prefix)
                candidate = (floor + cost, (prefix, *path))
                if label not in best or candidate < best[label]:
                    best[label] = candidate
        tables.append(best)
    return tables[::-1]


def resources(setup, spec):
    ntiles = spec["tiles_per_input_pattern"]
    mode = setup["mode"]
    packets = ntiles * (36 if mode == "direct" else 16)
    returns = ntiles * (32 if mode == "external" else 8)
    latency, interval, slots, issue, _, _ = setup["rate"]
    converter = max(Fraction(latency, slots), interval)
    ticks = spec["token_ticks"]
    return {m: max((2 * packets - m) * issue, m * converter, (2 * packets - m + returns) * ticks)
            for m in range(packets + 1)}


def floor_for(prefixes, used, chains, resource, suffix):
    depth = len(prefixes)
    return min(max(resource[used + n], chains + d) for n, (d, _) in suffix[depth].items())


def simulate(setup, group, spec, link, calendar, prefixes=None, *, masks=None):
    p, _, selected = compile_program(setup, group, spec, link, prefixes, masks=masks)
    cycle = solve(p, spec["tiles_per_input_pattern"], spec["token_ticks"])
    lower = max(Fraction(*cycle["relaxed"]), cycle["shared_work"])
    ends, _, _ = evaluate(p, calendar, spec["token_ticks"], lending=True)
    witness = find(p, ends, spec, calendar)
    upper = Fraction(witness["period"], witness["patterns"]) if witness is not None else None
    assert upper is None or lower <= upper
    return dict(prefixes=prefixes, selected=selected, lower=encode(lower), upper=encode(upper) if upper else None,
                cycle=cycle, witness=witness)


def search_pattern(setup, group, spec, link, search):
    options = tile_options(setup, group, spec)
    seeds = [tuple(0 for _ in group), tuple(max(choices) for choices in options)]

    def evaluate_choice(prefixes):
        return simulate(setup, group, spec, link, search["calendar"], prefixes)

    return search_options(setup, group, spec, search, options, seeds, evaluate_choice)


def search_options(setup, group, spec, search, options, seeds, evaluate_choice, size=prefix_size):
    suffix = suffix_tables(options, size)
    resource = resources(setup, spec)
    initial = floor_for((), 0, 0, resource, suffix)
    candidates = {}
    winner = None
    best = None

    def inspect(prefixes, lower):
        nonlocal winner, best
        if prefixes in candidates:
            return
        result = evaluate_choice(prefixes)
        assert lower <= Fraction(*result["lower"])
        candidates[prefixes] = result
        if result["upper"] is not None:
            current = Fraction(*result["upper"])
            if best is None or (current, prefixes) < (best, winner):
                winner, best = prefixes, current

    representatives = sorted((max(resource[n], cost), path) for n, (cost, path) in suffix[0].items())
    for prefixes in [*seeds, *(path for _, path in representatives[:4])]:
        inspect(prefixes, max(resource[sum(map(size, prefixes))], sum(options[j][p] for j, p in enumerate(prefixes))))
    assert winner is not None
    queue = [(initial, 0, (), 0, 0)]
    expanded = 0
    while queue and queue[0][0] < best and len(candidates) < search["leaf_budget"]:
        lower, _, prefix, used, chains = heappop(queue)
        if len(prefix) == len(options):
            inspect(prefix, lower)
            continue
        expanded += 1
        for p, local in options[len(prefix)].items():
            nxt = (*prefix, p)
            narrowed = used + size(p)
            cost = floor_for(nxt, narrowed, chains + local, resource, suffix)
            heappush(queue, (cost, -len(nxt), nxt, narrowed, chains + local))
    floor = min([Fraction(*candidate["lower"]) for candidate in candidates.values()]
                + ([queue[0][0]] if queue else []))
    assert floor <= best
    return dict(setup=setup, tiles=[row["key"] for row in group], options=[list(x.items()) for x in options],
                tested=list(candidates.values()), frontier=[dict(prefix=p, lower=encode(lb))
                                                           for lb, _, p, _, _ in sorted(queue)],
                root_floor=encode(initial), lower=encode(floor), upper=encode(best), winner=winner,
                expanded=expanded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arg = parser.parse_args()
    result = []
    for setup, group, spec, link, search in cases():
        result.append(search_pattern(setup, group, spec, link, search))
        print(json.dumps({"setup": setup, "tested": len(result[-1]["tested"])}), flush=True)
    arg.output.mkdir(parents=True, exist_ok=False)
    (arg.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps({"cases": result}, sort_keys=True).encode(), mtime=0))


if __name__ == "__main__":
    main()
