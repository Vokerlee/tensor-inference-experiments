"""Certify mixed cohort storage plans for a fixed consumer event order."""

import argparse
from collections import Counter
from functools import cache
import gzip
import io
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_panel_lifetime import epochs
from ltx_lookahead_live_state import (PIPELINE_PROTOCOL, POLICIES, PROTOCOL as LIVE_PROTOCOL,
                                     ROOT, checked, cohort_ledger, row_plans, row_trace, schedule)


PROTOCOL = ROOT / "data/ltx-cohort-capacity-20261216/protocol.json"
SCHEDULE_ARCHIVE = "reports/statistics/2026-12-16-ltx-lookahead-live-state/evidence.zip"
SETTING = ("mode", "stripe", "calls", "cohort", "tolerance", "raw_bytes")


def plus(a, b):
    return tuple(x+y for x, y in zip(a, b, strict=True))


def maximum(base, columns, choices):
    total = base
    for group, option in zip(columns, choices, strict=True):
        total = plus(total, group[option])
    return max(total)


def active_options(group):
    indices = []
    for i, current in enumerate(group):
        if any(j != i and (j < i or alternative != current) and
               all(a <= b for a, b in zip(alternative, current, strict=True))
               for j, alternative in enumerate(group)):
            continue
        indices.append(i)
    return tuple(indices)


def memory_search(base, profiles, limit):
    """Branch bounds on a shared assignment, with a retained unvisited frontier."""
    variables = sorted(range(len(profiles)), key=lambda g: -max(
        max(column)-min(column) for column in zip(*profiles[g], strict=True)))
    columns = [profiles[i] for i in variables]
    alternatives = list(map(active_options, columns))
    count = len(columns)
    seed_candidates = [tuple([mode]*count) for mode in range(len(columns[0]))]
    seed = min(seed_candidates, key=lambda a: (maximum(base, columns, a), a))
    best = maximum(base, columns, seed)
    incumbent = seed
    suffix = [None]*count + [(0,)*len(base)]
    for i in range(count-1, -1, -1):
        mins = tuple(map(min, zip(*(columns[i][j] for j in alternatives[i]), strict=True)))
        suffix[i] = plus(suffix[i+1], mins)

    root = max(plus(base, suffix[0]))
    stack = [(root, 0, base, ())]
    nodes = leaves = 0
    while stack and nodes < limit:
        bound, depth, peak, chosen = stack.pop()
        nodes += 1
        if bound >= best:
            continue
        if depth == count:
            leaves += 1
            best, incumbent = bound, chosen
            continue
        successor = []
        for option in alternatives[depth]:
            extended = plus(peak, columns[depth][option])
            lower = max(plus(extended, suffix[depth+1]))
            if lower < best:
                successor.append((lower, depth+1, extended, (*chosen, option)))
        stack.extend(sorted(successor, reverse=True))
    lower = min((node[0] for node in stack), default=best)
    choice = [None]*count
    for original, option in zip(variables, incumbent, strict=True):
        choice[original] = option
    return dict(peak=best, lower=min(lower, best), root=root, plan=tuple(choice),
                nodes=nodes, leaves=leaves, frontier=len(stack))


def compile_profiles(stages, ledger_by_policy, n, directions):
    """Credit vector at every stage in both stripe directions."""
    base = []
    data = [[[] for _ in ledger_by_policy] for _ in range(n)]
    for reverse in directions:
        ledger = [iter(profile[reverse]) for profile in ledger_by_policy]
        resident = [[0]*len(ledger_by_policy) for _ in range(n)]
        for _ in range(8):
            wave = 0
            for _, _, _, _, scratch, outgoing in stages:
                base.append(scratch)
                pending = [next(axis) for axis in ledger] if outgoing else []
                for g in range(n):
                    for j in range(len(ledger_by_policy)):
                        live = resident[g][j]
                        data[g][j].append(live+(pending[j][0] if outgoing and g == wave else 0))
                if outgoing:
                    resident[wave] = [live+delta for live, (_, delta, _) in
                                      zip(resident[wave], pending, strict=True)]
                    wave += 1
            assert wave == n
        assert all(not any(group) for group in resident)
        assert all(next(axis, None) is None for axis in ledger)
    return tuple(base), [tuple(map(tuple, alternatives)) for alternatives in data]


def interpolate(ledgers, choice):
    count = len(choice)
    return {reverse: [ledgers[m][reverse][panel*count+i] for panel in range(8)
                      for i, m in enumerate(choice)] for reverse in (False, True)}


def reserve_walk(base, profiles, baseline, prefer, cap):
    """Preserve a complete feasible suffix reservation after each choice."""
    chosen = list(baseline)
    live = base
    for group, mode in zip(profiles, chosen, strict=True):
        live = plus(live, group[mode])
    assert max(live) <= cap
    changed = 0
    for i, mode in enumerate(prefer):
        if mode == chosen[i]:
            continue
        old, wanted = profiles[i][chosen[i]], profiles[i][mode]
        trial = tuple(a-b+c for a, b, c in zip(live, old, wanted, strict=True))
        if max(trial) <= cap:
            live = trial
            chosen[i] = mode
            changed += 1
    return dict(plan=tuple(chosen), peak=max(live), changed=changed)


def service_profiles(pipe, live, mode, stripe, count, stages, ledgers, tokens):
    """Lower bound phase duration and shared work even with full prefetch overlap."""
    weight_units = pipe["formats"][live["weight_format"]]
    basis = 27 if mode == "direct" else 48
    weight = basis*weight_units
    generation = pipe["operations_per_mixed_panel"] if mode == "mix" else 0
    resident = (basis+(32 if mode == "mix" else 0))*weight_units*pipe["token_bytes"]
    double_fit = 2*resident+max(row[3] for row in stages) <= pipe["argument_bytes"]
    phases = []
    data = [[[] for _ in ledgers] for _ in range(count)]
    for stripe_id in range(16//stripe):
        axes = [iter(profile[bool(stripe_id % 2)]) for profile in ledgers]
        for panel in range(8):
            wave = link_work = vector_work = empty_duration = 0
            for link, array, vector, _, _, out in stages:
                link = link-2*out+(16*out if panel == 7 else 0)
                link_work += link
                vector_work += vector
                if out:
                    for j, axis in enumerate(axes):
                        work = tokens*next(axis)[2]
                        data[wave][j].extend((max(link, array, vector+work), work))
                    wave += 1
                else:
                    empty_duration += max(link, array, vector)
            assert wave == count
            fill = weight if panel < 7 else 0
            make = generation if panel < 7 else 0
            if double_fit:
                phases.append((empty_duration, link_work+fill, vector_work+make, 0))
            else:
                phases.append((empty_duration, link_work, vector_work, fill+make))
        assert all(next(axis, None) is None for axis in axes)
    return weight+generation, phases, [tuple(map(tuple, alternatives)) for alternatives in data]


def service_lower(start, phases, work):
    return start+sum(max(empty+d, link, vector+added)+serial
                     for (empty, link, vector, serial), d, added in
                     zip(phases, work[::2], work[1::2], strict=True))


def certify_time(base, profiles, service, cap, incumbent, limit, exact):
    """Certify fixed-order service over feasible assignments up to a node budget."""
    start, phases, work = service
    count = len(profiles)
    options = len(profiles[0])
    memory_min = [None]*count+[(0,)*len(base)]
    work_min = [None]*count+[(0,)*(2*len(phases))]
    for i in range(count-1, -1, -1):
        memory_min[i] = plus(memory_min[i+1], tuple(map(min, zip(*profiles[i], strict=True))))
        work_min[i] = plus(work_min[i+1], tuple(map(min, zip(*work[i], strict=True))))

    best_plan = incumbent
    best = exact(best_plan)["elapsed"]
    root = service_lower(start, phases, work_min[0])
    assert root <= best
    stack = [(root, 0, base, work_min[count], ())]
    visited = leaves = 0
    while stack and visited < limit:
        lower, depth, credit, effort, selected = stack.pop()
        visited += 1
        if lower >= best:
            continue
        if depth == count:
            leaves += 1
            actual = exact(selected)
            assert actual["fits"] and lower <= actual["elapsed"]
            if actual["elapsed"] < best:
                best, best_plan = actual["elapsed"], selected
            continue
        children = []
        for mode in range(options):
            new_credit = plus(credit, profiles[depth][mode])
            if max(plus(new_credit, memory_min[depth+1])) > cap:
                continue
            new_effort = plus(effort, work[depth][mode])
            bound = service_lower(start, phases, plus(new_effort, work_min[depth+1]))
            if bound < best:
                children.append((bound, depth+1, new_credit, new_effort, (*selected, mode)))
        stack.extend(sorted(children, reverse=True))
    lower = min((node[0] for node in stack), default=best)
    return dict(root=root, lower=min(best, lower), upper=best, plan=best_plan,
                visited=visited, leaves=leaves, frontier=len(stack))


def controls():
    # Componentwise minima use mutually exclusive choices.
    example = [(tuple((6, 0)), tuple((0, 6)))]
    actual = memory_search((0, 0), example, 8)
    assert (actual["root"], actual["lower"], actual["peak"]) == (0, 6, 6)
    count = 0
    for entries in product((0, 2), repeat=8):
        groups = [(entries[:2], entries[2:4]), (entries[4:6], entries[6:])]
        truth = min(maximum((1, 0), groups, x) for x in product(range(2), repeat=2))
        answer = memory_search((1, 0), groups, 12)
        cutoff = memory_search((1, 0), groups, 1)
        assert answer["peak"] == answer["lower"] == truth
        assert cutoff["lower"] <= truth <= cutoff["peak"]
        assert maximum((1, 0), groups, cutoff["plan"]) == cutoff["peak"]
        guarded = reserve_walk((1, 0), groups, answer["plan"], (1, 1), truth)
        assert guarded["peak"] <= truth
        # A small serial-weight phase with a distinct vector objective.
        work = [((3, 5), (1, 3)), ((7, 0), (1, 9))]
        service = (4, [(1, 10, 4, 3)], work)

        def exact(choice):
            elapsed = service_lower(4, service[1], plus(work[0][choice[0]], work[1][choice[1]]))
            return dict(elapsed=elapsed, fits=maximum((1, 0), groups, choice) <= truth)

        timings = [exact(p)["elapsed"] for p in product(range(2), repeat=2) if exact(p)["fits"]]
        timed = certify_time((1, 0), groups, service, truth, answer["plan"], 12, exact)
        assert timed["upper"] == timed["lower"] == min(timings)
        count += 1
    return count


def evaluate(cfg, live, pipe, rows):
    settings = {}
    with ZipFile(io.BytesIO(checked(SCHEDULE_ARCHIVE, cfg["schedule_archive_sha256"]))) as archive:
        last = json.loads(gzip.decompress(archive.read("cases.json.gz")))["cases"]
    for case in last:
        if case["tolerance"] in cfg["thresholds"]:
            key = tuple(case[k] for k in SETTING)
            settings.setdefault(key, {}).setdefault(case["work"], {})[case["policy"]] = case
    traces = {}
    for k, reverse, widths, original, delayed in rows:
        for raw, policy in product(live["raw_scalar_bytes"], POLICIES):
            result = row_trace(policy, raw*128, live["moment_state_bytes"], live["cutoff_record_bytes"],
                               widths, original, delayed)
            traces.setdefault((k, raw, policy), {}).setdefault(reverse, []).append(result)
    output = []
    cap = pipe["result_bytes"]
    for key, archived in settings.items():
        mode, stripe, calls, cohort, k, raw = key
        count = stripe*calls//cohort
        if count > cfg["maximum_cohorts"] or min(abs(case["result_peak"]-cap)
                for name, case in archived[0].items() if name != "exact") > cfg["near_capacity_bytes"]:
            continue
        ledgers = [dict((rev, cohort_ledger(traces[k, raw, policy], 8, stripe*calls, cohort, rev))
                        for rev in (False, True)) for policy in POLICIES]
        stages = list(epochs(mode, stripe*calls, cohort))
        directions = (False,) if stripe == 16 else (False, True)
        base, profiles = compile_profiles(stages, ledgers, count, directions)
        best = memory_search(base, profiles, cfg["search_nodes"])

        @cache
        def replay(choice, work):
            result = schedule(pipe, live, mode, stripe, calls, cohort, work, interpolate(ledgers, choice))
            assert result["result_peak"] == maximum(base, profiles, choice)
            return result

        for j, name in enumerate(POLICIES):
            actual = replay((j,)*count, 0)
            assert all(actual[field] == archived[0][name][field] for field in actual)
        timings = {}
        for work, prior in archived.items():
            fitting = [(r["elapsed"], j) for j, name in enumerate(POLICIES) for r in (prior[name],) if r["fits"]]
            baseline = min(fitting) if fitting else None
            options = []
            if replay(best["plan"], work)["fits"]:
                options.append((replay(best["plan"], work)["elapsed"], best["plan"]))
            if baseline:
                saved = (baseline[1],)*count
                assert replay(saved, work)["elapsed"] == baseline[0]
                reserved = reserve_walk(base, profiles, saved, best["plan"], cap)
                options.append((replay(reserved["plan"], work)["elapsed"], reserved["plan"]))
                options.append((baseline[0], saved))
            if not options:
                timings[work] = dict(uniform=None, mixed=None)
                continue
            elapsed, chosen = min(options)
            for _ in range(cfg["time_improvement_passes"]):
                neighbours = []
                for index in range(count):
                    for variant in range(len(POLICIES)):
                        if variant == chosen[index]:
                            continue
                        option = (*chosen[:index], variant, *chosen[index+1:])
                        if maximum(base, profiles, option) <= cap:
                            trial = replay(option, work)
                            if trial["fits"] and trial["elapsed"] < elapsed:
                                neighbours.append((trial["elapsed"], option))
                if not neighbours:
                    break
                elapsed, chosen = min(neighbours)
            compiled = service_profiles(pipe, live, mode, stripe, count, stages, ledgers, work)
            service = certify_time(base, profiles, compiled, cap, chosen, cfg["time_search_nodes"],
                                   lambda choice: replay(choice, work))
            timings[work] = dict(uniform=baseline, mixed=replay(service["plan"], work),
                                 choice=service["plan"], time_certificate=service,
                                 heuristic_elapsed=replay(chosen, work)["elapsed"])
        output.append(dict(zip(SETTING, key, strict=True), cohorts=count,
                           uniform_peak=min(case["result_peak"] for case in archived[0].values()),
                           optimum=best, service=timings))
    return dict(cases=output, controls=controls(), policies=POLICIES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    cfg = json.loads(PROTOCOL.read_bytes())
    live = json.loads(LIVE_PROTOCOL.read_bytes())
    pipe = json.loads(PIPELINE_PROTOCOL.read_bytes())
    rows, _ = row_plans(live)
    result = evaluate(cfg, live, pipe, rows)
    target.mkdir(parents=True, exist_ok=True)
    (target/"cases.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    counts = Counter()
    for case in result["cases"]:
        opt = case["optimum"]
        counts["cases"] += 1
        counts["proof_complete"] += opt["lower"] == opt["peak"]
        counts["peak_improved"] += opt["peak"] < case["uniform_peak"]
        for work, compare in case["service"].items():
            if compare["mixed"]:
                counts[f"fit/{work}"] += 1
                certificate = compare["time_certificate"]
                counts[f"time_certified/{work}"] += certificate["lower"] == certificate["upper"]
                counts[f"time_search_improved/{work}"] += certificate["upper"] < compare["heuristic_elapsed"]
                if compare["uniform"] is None:
                    counts[f"new/{work}"] += 1
                else:
                    counts[f"faster/{work}"] += compare["mixed"]["elapsed"] < compare["uniform"][0]
    print(json.dumps(dict(**counts, controls=result["controls"]), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
