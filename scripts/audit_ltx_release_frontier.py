"""Validate release frontiers without reusing their dominance rule."""

import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from ltx_release_frontier import Service, Trace


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ltx-release-frontier-20261216/protocol.json"


def frozen_groups(spec):
    parent_blob = (ROOT / spec["admission_protocol"]).read_bytes()
    assert sha256(parent_blob).hexdigest() == spec["admission_protocol_sha256"]
    parent = json.loads(parent_blob)
    source = ROOT / parent["numerical_evidence"]
    assert sha256(source.read_bytes()).hexdigest() == parent["numerical_evidence_sha256"]
    batches = defaultdict(list)
    with zipfile.ZipFile(source) as archive:
        for record in archive.read("cases.jsonl").splitlines():
            row = json.loads(record)
            batches[(*row["labels"][:3], row["fixture"])].append(row)
    strata = defaultdict(list)
    for batch in batches.values():
        size = spec["cohort_size"]
        for offset in range(0, len(batch), size):
            group = batch[offset:offset+spec["rows"]]
            strata[(*group[0]["labels"][:2], group[0]["fixture"])].append(group)
    for stratum in strata.values():
        yield stratum[0]
        yield stratum[-1]


def model(codes, ready, enc, dec):
    sizes = tuple(tuple((65, 129, 256)[code] for code in row)+(0,) for row in codes)
    release = tuple(tuple(0 if ready == "warm" else 2*i+(2 if i % 2 else 5)*p
                          for p in range(len(row))) for i, row in enumerate(sizes))
    cost = tuple(tuple(1 + enc*(0 < size < 256) for size in row) for row in sizes)
    duration = tuple(9 + dec*sum(code < 2 for code in row) for row in codes)
    return sizes, release, cost, duration


def can_write(sizes, cap, mode, counts, head, row, physical=False):
    live = range(head, len(sizes))
    chunk = sizes[row][counts[row]]
    use = 256 if mode == "blind_bound" and chunk else chunk
    stored = [sum(sizes[i][:counts[i]]) + (use if i == row else 0) for i in live]
    if physical:
        return sum(stored) <= cap
    for i, k in enumerate(live):
        pending = sizes[k][counts[k]+(k == row):]
        need = sum(pending) if mode == "all_sizes" else 256*sum(x > 0 for x in pending)
        if sum(stored[i:])+need > cap:
            return False
    return True


def completed_releases(counts, current, finish, sizes, duration):
    updated = list(current)
    for row in range(len(updated), len(counts)):
        if counts[row] < len(sizes[row]):
            break
        ready = max(finish, updated[-1] if updated else 0)
        updated.append(ready + duration[row])
    return tuple(updated)


def verify_trace(result, inputs, cap, mode, oldest=False):
    sizes, arrival, duration, vector = inputs
    counts, release, time = [0]*len(sizes), (), 0
    for row, position, issue in result["issues"]:
        assert position == counts[row] < len(sizes[row])
        assert issue >= max(time, arrival[row][position])
        assert can_write(sizes, cap, mode, counts, sum(t <= issue for t in release), row)
        if oldest:
            for now in range(time, issue+1):
                head = sum(t <= now for t in release)
                ready = [i for i in range(len(counts)) if counts[i] < len(sizes[i])
                         and arrival[i][counts[i]] <= now and can_write(sizes, cap, mode, counts, head, i)]
                if ready:
                    assert now == issue and ready[0] == row
                    break
        counts[row] += 1
        time = issue + duration[row][position]
        release = completed_releases(counts, release, time, sizes, vector)
        if release:
            recovered = [max(time, release[-1]-sum(vector[i+1:len(release)]))
                         for i in range(len(release))]
            assert recovered == [max(time, due) for due in release]
    assert counts == list(map(len, sizes))
    assert result["last"] == release[-1]


@lru_cache(maxsize=256)
def first_finish(inputs, cap, mode, upper):
    """Expand absolute ticks and legal writes; deduplicate identical timing states only."""
    sizes, arrivals, duration, vector = inputs
    totals = tuple(map(len, sizes))
    start = (0,)*len(totals)
    buckets = [set() for _ in range(upper+1)]
    buckets[0].add((start, ()))
    best = upper+1
    flow_left = tuple(tuple(sum(row[p:]) for p in range(len(row)+1)) for row in duration)

    @lru_cache(maxsize=None)
    def allowed(counts, head, row):
        return can_write(sizes, cap, mode, counts, head, row, mode == "all_sizes")

    @lru_cache(maxsize=None)
    def row_finish(row, count, time):
        for arrival, take in zip(arrivals[row][count:], duration[row][count:], strict=True):
            time = max(time, arrival)+take
        return time

    def queue(time, counts, releases):
        normalized = tuple(t if t > time else 0 for t in releases)
        buckets[time].add((counts, normalized))

    for now, entries in enumerate(buckets):
        if now >= best:
            break
        for counts, releases in entries:
            if counts == totals:
                best = min(best, max(now, releases[-1]))
                continue
            if now + sum(flow_left[i][p] for i, p in enumerate(counts)) + vector[-1] >= best:
                continue
            earliest_vector = releases[-1] if releases else 0
            for i in range(len(releases), len(totals)):
                earliest_vector = max(earliest_vector, row_finish(i, counts[i], now)) + vector[i]
            if earliest_vector >= best:
                continue
            if now + 1 <= upper:
                queue(now+1, counts, releases)
            head = sum(t == 0 for t in releases)
            for row, p in enumerate(counts):
                if p == totals[row] or arrivals[row][p] > now or not allowed(counts, head, row):
                    continue
                finish = now + duration[row][p]
                if finish > upper:
                    continue
                after = counts[:row] + (p+1,) + counts[row+1:]
                new = completed_releases(after, releases, finish, sizes, vector)
                queue(finish, after, new)
        entries.clear()
    return best


def controls():
    small = Trace(((65,), (65,)), ((2,), (0,)), ((1,), (3,)), (7, 1))
    service = Service(small, 512, "blind_bound")
    greedy = service.greedy()
    exact = service.optimize(greedy)
    scalar = service.optimize(greedy, scalar=True)
    assert (exact["last"], scalar["last"]) == (11, 12)
    inputs = small.sizes, small.arrivals, small.duration, small.vector
    assert first_finish(inputs, 512, "blind_bound", 11) == 11

    future = Trace(((65,), (129,)), ((5,), (0,)), ((1,), (3,)), (1, 1))
    inputs = future.sizes, future.arrivals, future.duration, future.vector
    for mode, expected in (("current_size", 10), ("all_sizes", 8)):
        service = Service(future, 320, mode)
        result = service.optimize(service.greedy())
        assert result["last"] == expected
        assert first_finish(inputs, 320, mode, expected) == expected
    return 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    stats = defaultdict(lambda: dict(cases=0, blind_order=0, current_width=0, future_widths=0,
                                     scalar_loss=0, largest_frontier=0))
    witnesses = {}
    checked = 0
    configs = set(product(spec["capacities"], spec["readiness"]))
    for records, group in zip(frozen_groups(spec), report["groups"], strict=True):
        assert group["keys"] == [r["labels"] for r in records] and group["fixture"] == records[0]["fixture"]
        assert len(group["cases"]) == len(configs)
        assert {tuple(case["config"]) for case in group["cases"]} == configs
        codes = tuple(tuple(row["policies"]["32"]["prefix"]["choices"]) for row in records)
        for case in group["cases"]:
            capacity, readiness = case["config"]
            inputs = model(codes, readiness, *spec["codec"])
            observed = case["results"]
            assert set(observed) == set(spec["modes"])
            summary = stats[readiness]
            scalar_losses = []
            for mode, result in observed.items():
                for kind in ("optimal", "scalar", "oldest"):
                    verify_trace(result[kind], inputs, capacity, mode, kind == "oldest")
                optimum = result["optimal"]["last"]
                assert first_finish(inputs, capacity, mode, optimum) == optimum, (mode, case["config"], group["keys"])
                assert optimum <= result["scalar"]["last"] <= result["oldest"]["last"]
                summary["largest_frontier"] = max(summary["largest_frontier"], result["optimal"]["largest_frontier"])
                scalar_losses.append((result["scalar"]["last"]-optimum, mode))
                checked += 1
            oldest = observed["blind_bound"]["oldest"]["last"]
            blind = observed["blind_bound"]["optimal"]["last"]
            current = observed["current_size"]["optimal"]["last"]
            future = observed["all_sizes"]["optimal"]["last"]
            assert oldest >= blind >= current >= future
            scalar_loss, worst_mode = max(scalar_losses)
            summary["cases"] += 1
            gains = dict(blind_order=oldest-blind, current_width=blind-current,
                         future_widths=current-future, scalar_loss=scalar_loss)
            for key, gain in gains.items():
                summary[key] += gain > 0
                if gain > witnesses.get(key, {"difference": 0})["difference"]:
                    witnesses[key] = dict(difference=gain, keys=group["keys"], fixture=group["fixture"],
                                          config=case["config"], times=[oldest, blind, current, future],
                                          scalar_mode=worst_mode)
    result = dict(settings=checked, cohorts=len(report["groups"]), totals=dict(stats),
                  witnesses=witnesses, controls=controls())
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
