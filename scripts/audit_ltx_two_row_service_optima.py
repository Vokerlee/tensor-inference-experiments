"""Check FIFO optimums by independent time-indexed reachability."""

import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ltx-two-row-service-optima-20261216/protocol.json"


def frozen_pairs(spec):
    parent_blob = (ROOT / spec["admission_protocol"]).read_bytes()
    assert sha256(parent_blob).hexdigest() == spec["admission_protocol_sha256"]
    parent = json.loads(parent_blob)
    payload = (ROOT / parent["numerical_evidence"]).read_bytes()
    assert sha256(payload).hexdigest() == parent["numerical_evidence_sha256"]
    batches = defaultdict(list)
    with zipfile.ZipFile(ROOT / parent["numerical_evidence"]) as archive:
        for record in archive.read("cases.jsonl").splitlines():
            row = json.loads(record)
            batches[(*row["labels"][:3], row["fixture"])].append(row)
    for batch in batches.values():
        size = spec["cohort_size"]
        for off in range(0, len(batch), size):
            block = batch[off:off+size]
            yield block[:2]
            yield block[-2:]


def admissible(sizes, prefixes, chosen, released, capacity, mode, physical=False):
    live = [1] if released else [0, 1]
    widths = {r: sum(sizes[r][:prefixes[r]]) for r in live}
    panel = prefixes[chosen]
    widths[chosen] += 256 if mode == "blind_bound" and panel < 7 else sizes[chosen][panel]
    occupied = sum(widths.values())
    if physical:
        return occupied <= capacity
    for row in live:
        remaining = prefixes[row] + int(row == chosen)
        completion_bytes = (sum(sizes[row][remaining:]) if mode == "all_sizes"
                            else 256*max(0, 7-remaining))
        if occupied + completion_bytes > capacity:
            return False
        occupied -= widths[row]
    return True


def model(codes, ready, enc, dec):
    sizes = tuple(tuple((65, 129, 256)[code] for code in row) + (0,) for row in codes)
    release = tuple(tuple(0 if ready == "warm" else 2*i+(5-3*i)*p for p in range(8)) for i in range(2))
    cost = tuple(tuple(1 + enc*(0 < size < 256) for size in row) for row in sizes)
    vector = tuple(9 + dec*sum(code < 2 for code in row) for row in codes)
    return sizes, release, cost, vector


def check_trace(result, inputs, capacity, mode, greedy):
    sizes, release, cost, vector = inputs
    prefixes = [0, 0]
    now = 0
    release_first = float("inf")
    for row, panel, start in result["issues"]:
        assert panel == prefixes[row] < 8 and start >= max(now, release[row][panel])
        assert admissible(sizes, prefixes, row, start >= release_first, capacity, mode)
        if greedy:
            for t in range(now, start+1):
                candidates = [i for i in range(2) if prefixes[i] < 8
                              and t >= release[i][prefixes[i]]
                              and admissible(sizes, prefixes, i, t >= release_first, capacity, mode)]
                if candidates:
                    assert t == start and candidates[0] == row
                    break
        now = start + cost[row][panel]
        prefixes[row] += 1
        if row == 0 and prefixes[row] == 8:
            release_first = now + vector[0]
    assert prefixes == [8, 8]
    assert result["last"] == max(now, release_first) + vector[1]


@lru_cache(maxsize=4096)
def first_feasible_finish(inputs, capacity, mode, upper):
    """Expand all reachable idle and issue events, including needless idle."""
    sizes, release, cost, vector = inputs
    deadline = upper - vector[1]
    reachable = [set() for _ in range(deadline+1)]
    reachable[0].add((0, 0, -1))
    found = upper + 1
    allowed = {(first, second, row, released): admissible(
        sizes, (first, second), row, released, capacity, mode, physical=mode == "all_sizes")
        for first, second, row, released in product(range(9), range(9), range(2), (False, True))
        if (first, second)[row] < 8 and (not released or (row == 1 and first == 8))}
    remaining = tuple(tuple(sum(row[p:]) for p in range(9)) for row in cost)
    for now, states in enumerate(reachable):
        if now + vector[1] >= found:
            break
        for first, second, first_release in states:
            if first == second == 8:
                found = min(found, max(now, first_release) + vector[1])
                continue
            if now + remaining[0][first] + remaining[1][second] > min(deadline, found-vector[1]):
                continue
            if now < deadline:
                keep = 0 if 0 <= first_release <= now+1 else first_release
                reachable[now+1].add((first, second, keep))
            for row, count in enumerate((first, second)):
                if count == 8 or release[row][count] > now:
                    continue
                if not allowed[first, second, row, first_release == 0]:
                    continue
                finish = now + cost[row][count]
                if finish > deadline:
                    continue
                a = first + (row == 0)
                b = second + (row == 1)
                new_release = finish + vector[0] if first == 7 and a == 8 else first_release
                if 0 <= new_release <= finish:
                    new_release = 0
                reachable[finish].add((a, b, new_release))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    stats = defaultdict(lambda: dict(cases=0, blind_order=0, current_width=0, future_widths=0,
                                     greedy_current_slower=0))
    witnesses = {}
    checked = 0
    config_set = set(product(spec["capacities"], spec["readiness"]))
    for records, pair in zip(frozen_pairs(spec), report["pairs"], strict=True):
        assert pair["keys"] == [r["labels"] for r in records] and pair["fixture"] == records[0]["fixture"]
        codes = tuple(tuple(row["policies"]["32"]["prefix"]["choices"]) for row in records)
        assert len(pair["cases"]) == len(config_set)
        assert {tuple(case["config"]) for case in pair["cases"]} == config_set
        for case in pair["cases"]:
            capacity, readiness = case["config"]
            inputs = model(codes, readiness, *spec["codec"])
            observed = case["results"]
            assert set(observed) == set(spec["modes"])
            for mode in spec["modes"]:
                chosen = observed[mode]
                check_trace(chosen["optimal"], inputs, capacity, mode, False)
                check_trace(chosen["oldest"], inputs, capacity, mode, True)
                optimum = chosen["optimal"]["last"]
                assert first_feasible_finish(inputs, capacity, mode, optimum) == optimum, (mode, case["config"], codes)
                checked += 1
            oldest = observed["blind_bound"]["oldest"]["last"]
            blind = observed["blind_bound"]["optimal"]["last"]
            current = observed["current_size"]["optimal"]["last"]
            future = observed["all_sizes"]["optimal"]["last"]
            assert oldest >= blind >= current >= future
            values = dict(blind_order=oldest-blind, current_width=blind-current, future_widths=current-future,
                          greedy_current_slower=observed["current_size"]["oldest"]["last"]-oldest)
            summary = stats[readiness]
            summary["cases"] += 1
            for key, gain in values.items():
                summary[key] += gain > 0
                if gain > witnesses.get(key, {"difference": 0})["difference"]:
                    witnesses[key] = dict(difference=gain, fixture=pair["fixture"], keys=pair["keys"],
                                          config=case["config"], times=[oldest, blind, current, future],
                                          oldest_current=observed["current_size"]["oldest"]["last"])
    result = dict(settings=checked, cohorts=len(report["pairs"]), totals=dict(stats), witnesses=witnesses)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
