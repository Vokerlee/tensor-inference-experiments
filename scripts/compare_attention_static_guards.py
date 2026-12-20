"""Price a protected P/V decision against same-head certified static layouts."""

import argparse
from itertools import product
import json
from math import ceil
from pathlib import Path

from compare_attention_joint_decision import SCAN, SourceLayout, State, arrival, continuation_search, solve
from compare_attention_late_reader import INGRESS, PROFILES, compare
from compare_attention_prefetch_lead import select_cases
from compare_attention_protected_path import ROOT, TIMING, archive


TARGET, OTHER = 21, 18
CONTROL = ROOT / "reports/statistics/2026-12-20-attention-late-reader/result.json"
LAYOUTS = ("late_exact_unified", "late_exact_split_fast")


def audited_paths(case):
    return tuple(tuple(tuple(packet) for packet in path) for path, _ in case["paths"])


def eligibility(case, paths, divisor):
    assert audited_paths(case) == paths and divisor % case["k"] == 0
    ratio = divisor // case["k"]
    return tuple({i for i, (_, values) in enumerate(case["paths"]) if values[row][-1] <= limit // ratio}
                 for row, limit in enumerate(case["limits"]))


def residents(family, lead):
    return sorted({None, *(packet for path in family for packet in path)} if lead is not None else {None}, key=repr)


def preparation(lead, panel):
    return max(0, TIMING["panel_ticks"] - lead) if panel is not None else 0


def static_search(paths, allowed, ticks, cap, lead, source, *, lookahead=False):
    """Enumerate per-row certified partitions and all useful initial panels."""
    limit = paths[0][-1][1]
    end = source.exact_read_ticks(limit)
    proposals = []
    for ids in product(*map(sorted, allowed)):
        family = tuple(paths[i] for i in ids)
        unique = set().union(*family)
        issues = sum(map(len, family))
        for panel in residents(family, lead):
            # One request per distinct panel is necessary even with perfect
            # reuse. Every preparation and final return uses this same link.
            lower = preparation(lead, panel) + len(unique - {panel}) * TIMING["panel_ticks"]
            lower += issues * TIMING["lhs_ticks"] + 2 * TIMING["return_ticks"] + end
            proposals.append((lower, ids, panel))
    proposals.sort(key=lambda item: (item[0], item[1], repr(item[2])))
    best = None
    tied = []
    searched = 0
    for lower, ids, panel in proposals:
        if best is not None and lower > best:
            break
        family = tuple(paths[i] for i in ids)
        state = State(matrix=-ticks, resident=panel, prepared=preparation(lead, panel))
        query = continuation_search(ticks, cap, limit, INGRESS, source, lookahead=lookahead)
        outcome = query(family, state)
        query.cache_clear()
        searched += 1
        if outcome is None:
            continue
        assert outcome[0] >= lower
        if best is None or outcome[0] < best:
            best, tied = outcome[0], []
        if outcome[0] == best:
            tied.append(dict(ids=ids, panel=panel, outcome=outcome))
    assert tied
    return dict(best=min(tied, key=lambda row: (row["outcome"][1], row["ids"], repr(row["panel"]))),
                ties=tied, searched=searched, proposals=len(proposals))


def observation_ready(paths, all_words):
    times = sorted(arrival(key, row, INGRESS) for row, path in enumerate(paths)
                   for start, end, mode in path if all_words or mode == "direct"
                   for key in range(start, end))
    service = 0
    for ready in times:
        service = max(service, ready * SCAN) + 1
    return ceil(service / SCAN)


def protected_search(paths, accepted, fallback, ticks, cap, lead, source, scan):
    robust_paths = {row["ids"] for row in fallback["ties"]}
    deadline = fallback["best"]["outcome"][0]
    best = None
    tested = 0
    for accept_ids in sorted(set(accepted)):
        fast = tuple(paths[i] for i in accept_ids)
        gate = 0 if scan == "free" else observation_ready(fast, scan == "full")
        for reject_ids in sorted(robust_paths):
            slow = tuple(paths[i] for i in reject_ids)
            for panel in residents((*fast, *slow), lead):
                parameters = dict(ingress=INGRESS, resident=panel, prepared=preparation(lead, panel),
                                  source=source, observation_ready=gate)
                # Optimize the rejected branch first, while requiring a
                # strict improvement on acceptance over the common static
                # deadline. Then find the fastest acceptance at that refusal.
                inverse = solve(slow, fast, ticks, cap, fallback_deadline=deadline - 1, **parameters)
                tested += 1
                if inverse["protected"] is None:
                    continue
                new_deadline = inverse["protected"][0][0]
                forward = solve(fast, slow, ticks, cap, fallback_deadline=new_deadline, **parameters)
                pair = forward["protected"]
                assert pair is not None and pair[0][0] < deadline and pair[1][0] == new_deadline
                rank = (new_deadline - deadline, pair[0][0], pair[0][1], pair[1][1])
                if best is None or rank < best["rank"]:
                    best = dict(rank=rank, accept=accept_ids, reject=reject_ids, panel=panel,
                                observation=gate, protected=pair)
    return dict(best=best, tested=tested)


def evaluate(name, lead, cap, source):
    records = archive("attention-common-path-guard")["cases"]
    pair, other = (records[i] for i in (TARGET, OTHER))
    assert pair["head"] == other["head"] and pair["ticks"] == other["ticks"] == 4
    assert pair["pair"][0] == other["pair"][0] and pair["k"] == 128
    paths = audited_paths(pair)
    allowed = [eligibility(row, paths, pair["k"]) for row in (pair, other)]
    common = tuple(a & b for a, b in zip(*allowed, strict=True))
    ticks = pair["ticks"]
    _, fast, wide, control_ticks = next(row for row in select_cases() if row[0] == TARGET)
    assert control_ticks == ticks
    old = compare(fast, wide, ticks, cap, lead, source)
    archived = json.loads(CONTROL.read_bytes())["cases"]
    control = next(row for row in archived if row["case"] == TARGET)
    prior = next(row["paid"] for row in control["cases"] if row["name"] == name)
    assert json.dumps(old) == json.dumps(prior)

    specialized = [static_search(paths, options, ticks, cap, lead, source) for options in allowed]
    shared = static_search(paths, common, ticks, cap, lead, source)
    # Test the strongest independently scheduled recipe for each pair.
    # A same path on both rows also gives a single predeclared symmetric
    # recipe for every mask that is certified on both rows of that pair.
    adaptive = []
    for index, options in enumerate(allowed):
        pool = {row["ids"] for row in specialized[index]["ties"]}
        pool.update((i, i) for i in options[0] & options[1])
        refused = allowed[1 - index]
        contested = [(a, b) for a, b in pool if a not in refused[0] or b not in refused[1]]
        scans = ("free", "partial", "full")
        if specialized[index]["best"]["outcome"][0] >= shared["best"]["outcome"][0]:
            bounds = [dict(best=None, tested=0) for _ in scans]
        else:
            bounds = [protected_search(paths, contested, shared, ticks, cap, lead, source, scan)
                      for scan in scans]
        for result in bounds:
            if result["best"]:
                assert result["best"]["rank"][1] >= specialized[index]["best"]["outcome"][0]
        adaptive.append(dict(case=(TARGET, OTHER)[index], recipes=len(contested),
                             **{f"{scan}_scan": test for scan, test in zip(scans, bounds, strict=True)}))
    print(name, "old", old["fixed_wide"], old["fixed_narrow_if_certified"],
          "specialized", [r["best"]["outcome"][0] for r in specialized],
          "common", shared["best"]["outcome"][0],
          "guard", [(r["case"], r["recipes"], *(r[k]["best"]["rank"] if r[k]["best"] else None
                        for k in ("free_scan", "partial_scan", "full_scan"))) for r in adaptive], flush=True)
    return dict(name=name, allowed=[list(map(sorted, x)) for x in allowed], paths=paths,
                specialized=specialized, common=shared, adaptive=adaptive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=LAYOUTS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(*next(row for row in PROFILES if row[0] == args.layout)),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
