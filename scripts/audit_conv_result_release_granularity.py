"""Check result lifetime optima with explicit timed dependency graphs."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict, deque
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_cohort_service import frozen_root, rebuild_cohorts, reduced_modes

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-result-release-granularity-20261216/protocol.json"


def timing_graph(sequence, limits, rate):
    count, capacity, layout = limits
    latency, interval, credit, matrix, prepare, inverse = rate
    edges = defaultdict(list)
    values, parents = [], []

    def node(dependencies):
        index = len(values)
        values.append(0)
        parents.append(len(dependencies))
        for predecessor, lag in dependencies:
            edges[predecessor].append((index, lag))
        return index

    read = transform = previous_matrix = previous_return = previous_vector = None
    launches, commits, frees, release, allocated = [], [], [], [], []
    byte_prefix = [0]
    endpoints = []

    def free(node_id, size):
        release.append((node_id, size))
        byte_prefix.append(byte_prefix[-1] + size)

    for mode, plan in sequence:
        wino = mode == "winograd"
        per_site = not wino and layout in ("direct_site", "both")
        phased = wino and layout in ("winograd_phased", "both")
        waits = [(target, 16) for target in (read,) if target is not None]
        if len(frees) >= count:
            waits.append((frees[-count], 16))
        read = node(waits or [(node([]), 16)])
        if wino:
            waits = [(read, prepare)]
            if transform is not None:
                waits.append((transform, prepare))
            transform = node(waits)
        available = transform if wino else read
        bytes_needed = 10240 if wino else (512 if per_site else 2048)
        pending = Counter(deadline for deadline, *_ in plan["jobs"])
        targets = set(plan["targets"])
        first = None
        for cut, issues in enumerate(plan["duration"]):
            upstream = [(available, 0)]
            if previous_matrix is not None:
                upstream.append((previous_matrix, 0))
            takes_space = cut == 0 or (per_site and cut-1 in targets)
            if takes_space:
                expired = bisect_left(byte_prefix, byte_prefix[-1]+bytes_needed-capacity)
                assert expired < len(byte_prefix)
                if expired:
                    upstream.append((release[expired-1][0], 0))
            gate = node(upstream)
            if takes_space:
                allocated.append((gate, bytes_needed))
            ready = [(gate, issues*matrix)]
            for _ in range(pending[cut]):
                upstream = [(available, 0)]
                if launches:
                    upstream.append((launches[-1], interval))
                if len(commits) >= credit:
                    upstream.append((commits[-credit], 0))
                launches.append(node(upstream))
                expose = [(launches[-1], latency), (gate, 0)]
                if commits:
                    expose.append((commits[-1], 0))
                commits.append(node(expose))
                ready.append((commits[-1], issues*matrix))
            previous_matrix = node(ready)
            if cut not in targets:
                continue
            waits = [(previous_matrix, 2)]
            if previous_return is not None:
                waits.append((previous_return, 2))
            previous_return = node(waits)
            if not wino:
                waits = [(previous_return, 1)]
                if previous_vector is not None:
                    waits.append((previous_vector, 1))
                previous_vector = node(waits)
                first = previous_vector if first is None else first
                if per_site:
                    free(previous_vector, 512)
        frees.append(previous_matrix)
        if wino:
            waits = [(previous_return, inverse)]
            if previous_vector is not None:
                waits.append((previous_vector, inverse))
            inverse_done = node(waits)
            previous_vector = inverse_done
            if phased:
                free(inverse_done, 8192)
            for site in range(4):
                previous_vector = node([(previous_vector, 1)])
                if site == 0:
                    first = previous_vector
                if phased:
                    free(previous_vector, 512)
        if not per_site and not phased:
            free(previous_vector, bytes_needed)
        endpoints.append((first, previous_vector))

    queue = deque(i for i, count in enumerate(parents) if not count)
    processed = 0
    while queue:
        current = queue.popleft()
        processed += 1
        for successor, lag in edges[current]:
            values[successor] = max(values[successor], values[current]+lag)
            parents[successor] -= 1
            if parents[successor] == 0:
                queue.append(successor)
    assert processed == len(values)
    assert all(values[b] >= values[a] for (a, _), (b, _) in zip(release, release[1:]))
    events = [(values[point], size) for point, size in allocated]
    events.extend((values[point], -size) for point, size in release)
    used = 0
    for _, delta in sorted(events):
        used += delta
        assert 0 <= used <= capacity
    assert used == 0
    return [[values[a], values[b]] for a, b in endpoints]


def group_type(modes):
    winograd = modes.count("winograd")
    if winograd == len(modes):
        return "winograd"
    if winograd:
        return "mixed"
    return "direct"


def check_optima(group, setting, modes):
    observed = setting["result"]
    by_family = {}
    witnessed = set()
    count = 0
    for sequence in product(*(reduced_modes(tile, modes) for tile in group)):
        plans = [(mode, tile["plans"][mode]) for tile, mode in zip(group, sequence, strict=True)]
        times = timing_graph(plans, setting["limits"], setting["rate"])
        family = group_type(sequence)
        score = times[-1][-1]
        by_family[family] = min(by_family.get(family, score), score)
        chosen = observed["best"][family]
        if tuple(chosen["modes"]) == sequence:
            assert chosen["times"] == times and chosen["last"] == score
            witnessed.add(family)
        count += 1
    assert count == observed["leaves"] and witnessed == set(by_family)
    assert by_family == {key: value["last"] for key, value in observed["best"].items()}
    return by_family, count


def winner(result):
    difference = result["direct"]-result["winograd"]
    return "winograd" if difference > 0 else ("direct" if difference < 0 else "tie")


def audit(report, groups, spec, parent):
    counts, witnesses, total = defaultdict(Counter), {}, Counter()
    grid = list(product(spec["result_budget_bytes"], parent["rates"], spec["layouts"]))
    for record, group in zip(report["cohorts"], groups, strict=True):
        assert record["keys"] == [tile["key"] for tile in group] and record["family"] == group[0]["family"]
        cases = {}
        for case, (cap, rate, layout) in zip(record["tested"], grid, strict=True):
            assert case["limits"] == [spec["input_slots"], cap, layout] and case["rate"] == rate
            best, checked = check_optima(group, case, spec["choices"])
            cases[cap, tuple(rate), layout] = best
            counts[layout][winner(best)] += 1
            counts[layout]["mixed_strict"] += best["mixed"] < min(best["direct"], best["winograd"])
            total["settings"] += 1
            total["sequences"] += checked
        for cap, rate in product(spec["result_budget_bytes"], map(tuple, parent["rates"])):
            base = cases[cap, rate, "whole"]
            for layout in ("direct_site", "winograd_phased", "both"):
                result = cases[cap, rate, layout]
                assert all(result[key] <= base[key] for key in base)
                stats = counts[layout]
                for family in base:
                    stats[f"{family}_earlier"] += result[family] < base[family]
                old, new = winner(base), winner(result)
                if old != new:
                    stats["rank_change"] += 1
                    stats[f"{old}_to_{new}"] += 1
                    witnesses.setdefault(f"{layout}/{old}_to_{new}",
                        dict(keys=record["keys"], family=record["family"], cap=cap,
                             rate=rate, whole=base, phased=result))
    return dict(counts=dict(total), layouts={key: dict(value) for key, value in counts.items()},
                witnesses=witnesses, cohorts=len(groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    parent_blob = (ROOT / spec["cohort_protocol"]).read_bytes()
    assert sha256(parent_blob).hexdigest() == spec["cohort_protocol_sha256"]
    parent = json.loads(parent_blob)
    groups = rebuild_cohorts(frozen_root(parent), parent["cohort_size"])
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    result = audit(report, groups, spec, parent)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
