"""Exact shared-link scheduling for fixed attention issue and residency traces."""

import argparse
from collections import defaultdict, namedtuple
import gzip
from itertools import product, zip_longest
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/attention-shared-staging-20261216/protocol.json"
ARCHIVE = ROOT / "reports/statistics/2026-12-16-operand-retention-contract/evidence.zip"
Clock = namedtuple("Clock", "link matrix returns")


def load_cases():
    with ZipFile(ARCHIVE) as archive:
        return json.loads(gzip.decompress(archive.read("summary.json.gz")))["attention"]


def issue_trace(paths, order, residues=None):
    indices = [0] * len(paths)
    keys = []
    for row in order:
        index = indices[row]
        keys.append(paths[row][index])
        indices[row] += 1
    assert indices == list(map(len, paths))

    if residues is None:
        # The fixed interleave uses optimal eviction for its demand order.
        remaining = defaultdict(list)
        for pos in range(len(keys) - 1, -1, -1):
            remaining[keys[pos]].append(pos)
        residues = []
        resident = 0
        for key in keys:
            remaining[key].pop()
            available = {i for i in range(resident.bit_length()) if resident >> i & 1}
            available.add(key)
            available = {i for i in available if remaining[i]}
            resident = 1 << min(available, key=lambda i: remaining[i][-1]) if available else 0
            residues.append(resident)

    trace, resident = [], 0
    for row, key, after in zip(order, keys, residues, strict=True):
        assert after.bit_count() <= 1 and not after & ~(resident | (1 << key))
        trace.append((row, not bool(resident & (1 << key))))
        resident = after
    return trace


def admission(trace, capacity):
    rows = [row for row, _ in trace]
    first = {row: i for i, row in reversed(list(enumerate(rows)))}
    final = {row: i for i, row in enumerate(rows)}
    order = sorted(first, key=first.get)
    retire = sorted(final, key=final.get)
    gates = {first[row]: rank - capacity + 1 for rank, row in enumerate(order) if rank >= capacity}
    returns = {final[row]: rank for rank, row in enumerate(retire)}
    return gates, returns


def advance_matrix(prepared, drained, issued, clock, gating, returning, matrix_ticks):
    if prepared == issued or gating.get(issued, 0) > drained:
        return issued, clock
    start = max(clock.link, clock.matrix + matrix_ticks)
    ready = list(clock.returns)
    if issued in returning:
        ready[returning[issued]] = start + matrix_ticks
    return issued + 1, Clock(clock.link, start, tuple(ready))


def no_later(a, b):
    return (a.link <= b.link and a.matrix <= b.matrix
            and all(x <= y for x, y in zip(a.returns, b.returns, strict=True)))


def keep_frontier(bucket, clock, actions):
    if any(no_later(existing, clock) for existing, _ in bucket):
        return
    bucket[:] = [(existing, path) for existing, path in bucket if not no_later(clock, existing)]
    bucket.append((clock, actions))


def optimum(trace, capacity, matrix_ticks, rules):
    gates, returning = admission(trace, capacity)
    n, returns = len(trace), len(returning)
    initial = Clock(0, -matrix_ticks, (-1,) * returns)
    stack = {(0, 0, 0): [(initial, "")]}
    depth = 1
    for _ in range(n + returns):
        following = defaultdict(list)
        for (p, d, m), bucket in stack.items():
            for clock, actions in bucket:
                if p < n and m == p:
                    miss = trace[p][1]
                    start = max(clock.link, clock.matrix)
                    done = start + rules["lhs_ticks"] + miss * rules["panel_ticks"]
                    after = Clock(done, clock.matrix, clock.returns)
                    issued, after = advance_matrix(p + 1, d, m, after, gates, returning, matrix_ticks)
                    keep_frontier(following[p + 1, d, issued], after, actions + "P")
                if d < returns and clock.returns[d] >= 0:
                    done = max(clock.link, clock.returns[d]) + rules["return_ticks"]
                    releases = (*clock.returns[:d], -1, *clock.returns[d + 1:])
                    after = Clock(done, clock.matrix, releases)
                    issued, after = advance_matrix(p, d + 1, m, after, gates, returning, matrix_ticks)
                    keep_frontier(following[p, d + 1, issued], after, actions + "R")
        stack = following
        depth = max(depth, sum(map(len, stack.values())))
    outcomes = stack.get((n, returns, n))
    if not outcomes:
        return dict(done=None, actions=None, max_labels=depth)
    clock, actions = min(outcomes, key=lambda item: (item[0].link, item[1]))
    return dict(done=clock.link, actions=actions, max_labels=depth)


def orders(case, budget):
    paths = case["paths"]
    rec, = (r for r in case["records"] if r["panel_budget"] == 1 and r["row_budget"] == budget)
    rows, masks = zip(*rec["trace"], strict=True)
    opt = issue_trace(paths, rows, masks)
    rr = []
    for start in range(0, len(paths), budget):
        selected = range(start, min(start + budget, len(paths)))
        groups = zip_longest(*(list(range(len(paths[row]))) for row in selected))
        for group in groups:
            rr.extend(row for row, position in zip(selected, group, strict=True) if position is not None)
    fixed = issue_trace(paths, rr)
    assert sum(miss for _, miss in opt) == rec["optimum"]
    assert sum(miss for _, miss in fixed) == rec["baseline"]
    return {"minimum_loads": opt, "fixed_groups": fixed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    rules = json.loads(PROTOCOL.read_bytes())
    assert rules["retained_panels"] == 1
    summary = []
    for case in load_cases():
        schedules = []
        for capacity in rules["unfinished_rows"]:
            choices = orders(case, capacity)
            for matrix_ticks, (mode, trace) in product(rules["matrix_ticks"], choices.items()):
                result = optimum(trace, capacity, matrix_ticks, rules)
                schedules.append(dict(result, capacity=capacity, matrix_ticks=matrix_ticks, mode=mode,
                                      trace=trace, loads=sum(miss for _, miss in trace)))
        summary.append({"head": case["head"], "k": case["k"], "menu": case["menu"], "schedules": schedules})
    target.mkdir(parents=True, exist_ok=False)
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(summary, sort_keys=True).encode(), mtime=0))
    print(f"Optimized {sum(len(row['schedules']) for row in summary)} fixed traces", flush=True)


if __name__ == "__main__":
    main()
