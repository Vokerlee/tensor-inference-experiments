"""Co-optimize signed-admissible packet partitions and shared-link schedules."""

import argparse
from collections import defaultdict, namedtuple
from functools import cache
import gzip
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile

from attention_packet_operands import make_boxes, matched
from attention_packet_selection import CAPTURE, ROOT, plans, heads
from attention_shared_staging import Clock, keep_frontier


PROTOCOL = ROOT / "data/attention-joint-packets-20261216/protocol.json"
TIMING_RULES = ROOT / "data/attention-shared-staging-20261216/protocol.json"
REPORTS = ROOT / "reports/statistics"
State = namedtuple("State", "prefixes returned queue panel pending")


def archived(report, member="summary.json.gz"):
    with ZipFile(REPORTS / f"2026-12-16-{report}" / "evidence.zip") as archive:
        return json.loads(gzip.decompress(archive.read(member)))


def admissible(boxes, rows, width, n, budgets):
    family = []
    for row in range(rows):
        choices = plans(boxes, [row], width, n, "direct", 1)
        result = []

        def visit(at, path, bounds):
            if at == n:
                if max(bounds) <= budgets[row]:
                    result.append(path)
                return
            for end, mode, delta in choices[at]:
                sums = tuple(a + b for a, b in zip(bounds, delta, strict=True))
                visit(end, (*path, (at, end, mode)), sums)

        visit(0, (), (0,) * 128)
        family.append(sorted(result))
    return family


def minimal_only(family):
    return [[path for path in row if len(path) == min(map(len, row))] for row in family]


def choices_by_prefix(family):
    suffixes = defaultdict(list)
    moves = defaultdict(set)
    for path in family:
        for i in range(len(path) + 1):
            prefix, suffix = path[:i], path[i:]
            suffixes[prefix].append(suffix)
            if suffix:
                moves[prefix].add(suffix[0])
    return suffixes, {prefix: sorted(edges) for prefix, edges in moves.items()}


def finish_issue(state, clock, cap, ticks, moves):
    if state.pending is None:
        return state, clock
    row, panel = state.pending
    prefixes = state.prefixes
    live = sum(bool(prefix) and not (state.returned >> i & 1) for i, prefix in enumerate(prefixes))
    if not prefixes[row] and live == cap:
        return state, clock
    issued = (*prefixes[row], panel)
    new = (*prefixes[:row], issued, *prefixes[row + 1:])
    start = max(clock.link, clock.matrix + ticks)
    queue, releases = state.queue, clock.returns
    if issued not in moves[row]:
        queue = (*queue, row)
        releases = (*releases, start + ticks)
    return state._replace(prefixes=new, queue=queue, pending=None), Clock(clock.link, start, releases)


def search(family, baseline, cap, ticks, timing):
    catalog = sorted({packet for row in family for path in row for packet in path})
    indices = {packet: i for i, packet in enumerate(catalog)}
    coded = [[tuple(indices[packet] for packet in path) for path in paths] for paths in family]
    suffixes, moves = zip(*(choices_by_prefix(paths) for paths in coded), strict=True)
    ready = State(((),) * len(family), 0, (), -1, None)
    all_rows = (1 << len(family)) - 1
    frontier = {ready: [(Clock(0, -ticks, ()), ())]}
    best, trace = baseline["done"], None
    labels = 0
    lhs, load, ret = (timing[name] for name in ("lhs_ticks", "panel_ticks", "return_ticks"))

    @cache
    def remaining(prefixes, panel, pending):
        effective = prefixes
        if pending is not None:
            row, key = pending
            effective = (*effective[:row], (*effective[row], key), *effective[row+1:])
        before = sum(min(map(len, suffixes[i][prefix])) for i, prefix in enumerate(prefixes))
        after = sum(min(map(len, suffixes[i][prefix])) for i, prefix in enumerate(effective))
        miss = max(min(len(path) - (panel in path) for path in suffixes[i][prefix])
                   for i, prefix in enumerate(effective))
        return before, after, miss

    while frontier:
        waiting = defaultdict(list)
        for state, bucket in frontier.items():
            future, unprepared, misses = remaining(state.prefixes, state.panel, state.pending)
            for clock, actions in bucket:
                labels += 1
                if state.returned == all_rows:
                    if clock.link < best:
                        best, trace = clock.link, actions
                    continue
                work = unprepared * lhs + misses * load + (len(family) - state.returned.bit_count()) * ret
                matrix_floor = clock.matrix + (future + 1) * ticks + ret
                if state.pending is None and future:
                    matrix_floor = max(matrix_floor, clock.link + lhs + future * ticks + ret)
                if max(clock.link + work, matrix_floor) >= best:
                    continue
                if state.pending is None:
                    for row, prefix in enumerate(state.prefixes):
                        for panel in moves[row].get(prefix, ()):
                            miss = panel != state.panel
                            done = max(clock.link, clock.matrix) + lhs + miss * load
                            residents = (state.panel, panel) if miss else (panel,)
                            for keep in residents:
                                armed = state._replace(panel=keep, pending=(row, panel))
                                new, after = finish_issue(armed, Clock(done, clock.matrix, clock.returns),
                                                          cap, ticks, moves)
                                keep_frontier(waiting[new], after, (*actions, ("P", row, panel, keep)))
                if state.queue:
                    row, *tail = state.queue
                    clock_after = Clock(max(clock.link, clock.returns[0]) + ret,
                                        clock.matrix, clock.returns[1:])
                    retired = state._replace(returned=state.returned | (1 << row), queue=tuple(tail))
                    new, after = finish_issue(retired, clock_after, cap, ticks, moves)
                    keep_frontier(waiting[new], after, (*actions, ("R", row)))
        frontier = waiting
    remaining.cache_clear()
    return dict(done=best, labels=labels, catalog=catalog, actions=trace)


def references():
    prior = archived("attention-shared-staging")
    return {(tuple(record["head"]), record["k"], record["menu"], s["capacity"], s["matrix_ticks"]): s
            for record in prior for s in record["schedules"]
            if s["mode"] == "minimum_loads"}


def work_menu(family):
    return {(sum(map(len, paths)), len({packet for path in paths for packet in path}))
            for paths in product(*family)}


def targeted_pair(family, timing, ticks):
    lhs, load, ret = (timing[name] for name in ("lhs_ticks", "panel_ticks", "return_ticks"))

    def score(pair):
        chosen = [family[row] for row in pair]
        points = work_menu(chosen)
        minimum_issues = min(issues for issues, _ in points)
        lower = [(issues, max(lhs * issues + load * panels + 2 * ret, lhs + load + ticks * issues + ret))
                 for issues, panels in points]
        minimum = min(bound for _, bound in lower)
        phase = min(bound for issues, bound in lower if issues == minimum_issues)
        return (phase - minimum, sum(map(len, chosen)), tuple(-row for row in pair))

    return max(combinations(range(len(family)), 2), key=score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    cfg = json.loads(PROTOCOL.read_bytes())
    timing = json.loads(TIMING_RULES.read_bytes())
    old = references()
    captures = json.loads(CAPTURE.read_bytes())
    report, diagnostics, high = [], [], []
    for head, raw_p, raw_v, ep, ev in heads(captures):
        p, v = matched(raw_p, raw_v, ep, ev)
        boxes = [make_boxes(row, v, 64) for row in p]
        amplitude = max(abs(x) for y in raw_v for x in y)
        source = [sum(row) * amplitude for row in raw_p]
        for k in cfg["denominators"]:
            family = admissible(boxes, len(p), 64, len(v), [x // k for x in source])
            if head[0] == cfg["pair_resolution"]:
                pair = targeted_pair(family, timing, cfg["matrix_ticks"][0])
                chosen = [family[row] for row in pair]
                for ticks in cfg["matrix_ticks"]:
                    first = search(minimal_only(chosen), {"done": 10**9}, 2, ticks, timing)
                    joint = search(chosen, first, 2, ticks, timing)
                    high.append(dict(head=head, k=k, pair=pair, ticks=ticks, restricted=first, joint=joint))
                continue
            assert head[0] == cfg["resolution"]
            if list(head) == [256, 5, 0]:
                for ticks in [cfg["matrix_ticks"][0], cfg["matrix_ticks"][-1]]:
                    exact = search(family[:2], {"done": 10**9}, 2, ticks, timing)
                    diagnostics.append(dict(head=head, k=k, ticks=ticks, result=exact))
            restricted = minimal_only(family)
            for cap, ticks in product(cfg["row_credits"], cfg["matrix_ticks"]):
                common = old[tuple(head), k, "shared", cap, ticks]
                issue_first = old[tuple(head), k, "individual", cap, ticks]
                wide = old[tuple(head), cfg["denominators"][0], "bf16", cap, ticks]
                first = search(restricted, issue_first, cap, ticks, timing)
                baseline = min((dict(issue_first, reference="individual"), dict(common, reference="shared"),
                                dict(wide, reference="bf16")),
                               key=lambda result: result["done"])
                joint = search(family, min((first, baseline), key=lambda r: r["done"]), cap, ticks, timing)
                report.append(dict(head=head, k=k, capacity=cap, ticks=ticks, family=family,
                                   restricted=first, joint=joint, baseline=baseline["done"],
                                   baseline_choice=baseline["reference"], issue_first=issue_first["done"]))
    target.mkdir(parents=True, exist_ok=False)
    a, b, c, d = (0, 128, "bf16"), (128, 256, "bf16"), (256, 261, "bf16"), (0, 256, "direct")
    tight = [[(a, b, c)], [(a, b, c)]]
    loose = [[(a, b, c), (d, c)], [(a, b, c)]]
    fast = cfg["matrix_ticks"][0]
    control = {}
    for label, paths in (("tight", tight), ("loose_first", minimal_only(loose)), ("loose_joint", loose)):
        control[label] = search(paths, {"done": 10**9}, 2, fast, timing)
    payload = dict(cases=report, diagnostics=diagnostics, high_resolution=high, control=control)
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0))
    print(f"Optimized {len(report)} signed-admissible instances", flush=True)


if __name__ == "__main__":
    main()
