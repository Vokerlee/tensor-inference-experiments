"""Find the last safe P/V disclosure and price a fused ingress observation."""

import argparse
from gzip import decompress
from hashlib import sha256
from itertools import product
import json
from math import ceil
from pathlib import Path

from compare_attention_joint_decision import State, arrival, continuation_search, solve
from compare_attention_late_reader import INGRESS, PROFILES
from compare_attention_protected_path import ROOT, TIMING
from compare_attention_static_guards import preparation


PARENT = ROOT / "reports/statistics/2026-12-20-attention-static-guards/result.json.gz"
LANES = (16, 32, 64, 128)
RESERVES = (0, 16, 32)


def ready(family, scope, lanes=None):
    moments = sorted(arrival(key, row, INGRESS) for row, path in enumerate(family)
                     for start, end, mode in path if scope == "all" or mode == "direct"
                     for key in range(start, end))
    if lanes is None:
        return max(moments, default=0)
    service = 0
    for release in moments:
        service = max(service, release * lanes) + 1
    return ceil(service / lanes)


def candidates(record, cap, lead, source, full):
    paths = [tuple(tuple(packet) for packet in path) for path in record["paths"]]
    accepted, other = record["allowed"][1], record["allowed"][0]
    allowed = set(product(*accepted))
    if not full:
        allowed &= ({tuple(row["ids"]) for row in record["specialized"][1]["ties"]}
                    | {(i, i) for i in set(accepted[0]) & set(accepted[1])})
    allowed = [family for family in sorted(allowed)
               if any(index not in other[row] for row, index in enumerate(family))]
    deadline = record["common"]["best"]["outcome"][0]
    assert record["specialized"][0]["best"]["outcome"][0] == deadline
    reject_modes = {(tuple(row["ids"]), tuple(row["panel"]) if row["panel"] else None)
                    for row in (*record["common"]["ties"], *record["specialized"][0]["ties"])}
    limit = paths[0][-1][1]
    check = continuation_search(4, cap, limit, INGRESS, source)
    found = []
    for (reject, panel), accept in product(sorted(reject_modes, key=repr), allowed):
        fast, slow = tuple(paths[i] for i in accept), tuple(paths[i] for i in reject)
        lower = preparation(lead, panel) + len(set().union(*fast) - {panel}) * TIMING["panel_ticks"]
        lower += sum(map(len, fast)) * TIMING["lhs_ticks"] + 2 * TIMING["return_ticks"]
        lower += source.exact_read_ticks(limit)
        if lower >= deadline:
            continue
        initial = State(matrix=-4, resident=panel, prepared=preparation(lead, panel))
        fixed = check(slow, initial)
        earliest = check(fast, initial)
        if fixed is not None and fixed[0] <= deadline and earliest is not None and earliest[0] < deadline:
            found.append((accept, reject, panel, fast, slow))
    check.cache_clear()
    return deadline, found, len(reject_modes) * len(allowed)


def compare(record, cap, lead, source, reserve, full):
    deadline, menu, count = candidates(record, cap - reserve, lead, source, full)

    def test(entry, gate):
        accept, reject, panel, fast, slow = entry
        result = solve(fast, slow, 4, cap - reserve, ingress=INGRESS, resident=panel,
                       prepared=preparation(lead, panel), fallback_deadline=deadline,
                       source=source, observation_ready=gate)
        protected = result["protected"]
        return protected if protected is not None and protected[0][0] < deadline else None

    def latest(entry):
        lo, hi = 0, deadline - 1
        if test(entry, lo) is None:
            return None
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if test(entry, mid) is not None:
                lo = mid
            else:
                hi = mid - 1
        assert test(entry, lo + 1) is None
        return lo

    results = []
    for entry in menu:
        cutoff = latest(entry)
        if cutoff is None:
            continue
        accept, reject, panel, fast, _ = entry
        timing = {scope: {"wire": ready(fast, scope),
                          **{str(n): ready(fast, scope, n) for n in LANES}} for scope in ("direct", "all")}
        cases = {}
        for scope, rates in timing.items():
            cases[scope] = {width: test(entry, release) for width, release in rates.items() if release <= cutoff}
            assert all(value is not None for value in cases[scope].values())
        results.append(dict(accept=accept, reject=reject, panel=panel, cutoff=cutoff, timing=timing,
                            boundary=test(entry, cutoff), cases=cases))
    highest = max((row["cutoff"] for row in results), default=None)
    counts = {scope: {width: sum(width in row["cases"][scope] for row in results)
                      for width in ("wire", *map(str, LANES))} for scope in ("direct", "all")}
    return dict(deadline=deadline, reserve=reserve, full=full, proposals=count, remaining=len(menu),
                latest=highest, counts=counts, candidates=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("unified", "split"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    saved = PARENT.read_bytes()
    record = json.loads(decompress(saved))[args.layout]
    _, lead, cap, source = next(row for row in PROFILES if row[0] == record["name"])
    values = []
    for reserve, full in [(0, False), *((n, True) for n in RESERVES)]:
        row = compare(record, cap, lead, source, reserve, full)
        values.append(row)
        print(args.layout, reserve, full, row["latest"], row["counts"], flush=True)
    args.output.write_text(json.dumps(dict(parent_sha256=sha256(saved).hexdigest(), results=values),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
