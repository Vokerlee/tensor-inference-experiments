"""Tick-check causal launches and verify exact small-permutation controls."""

import argparse
from collections import Counter, defaultdict, deque
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-converter-launch-orders-20261216/protocol.json"


def frozen_path(spec, field):
    path = ROOT / spec[field]
    assert sha256(path.read_bytes()).hexdigest() == spec[f"{field}_sha256"]
    return path


def bank(deadline, owner, mode):
    if mode == "warm":
        return deadline + 1
    time = max(deadline, 2 * owner + 1)
    while mode == "stream-1p" and time in range(0, 31, 2):
        time += 1
    return time + 1


def output(matrix_ends, targets, service, inverse=None):
    results, vector = 0, []
    for target in targets:
        results = max(results, matrix_ends[target]) + service["return_service"]
        if inverse is None:
            vector.append(max(results, vector[-1] if vector else 0) + service["receiver_service"])
    if inverse is not None:
        vector = [results + inverse + i * service["receiver_service"] for i in range(1, 5)]
    return dict(first=vector[0], last=vector[-1], matrix=matrix_ends[-1])


def audit_ticks(plan, params, service, policy, limit):
    latency, interval, slots, matrix, mode = params
    jobs = plan["jobs"]
    now, cut, next_commit, converter_free = 0, 0, 0, 0
    ready = bank(0, plan["reads"]["0"], mode)
    arrivals, completed, launches, finish = [ready], [], [], {}
    missing = set(range(len(jobs)))
    speculative = 0
    needed = 0
    while cut < len(plan["duration"]):
        assert now <= limit
        if ready <= now:
            while next_commit in finish and finish[next_commit] <= now and jobs[next_commit][0] == cut:
                next_commit += 1
            if next_commit == len(jobs) or jobs[next_commit][0] > cut:
                end = now + matrix * plan["duration"][cut]
                completed.append(end)
                cut += 1
                if cut == len(plan["duration"]):
                    break
                source = plan["reads"].get(str(cut))
                ready = end if source is None else bank(end, source, mode)
                arrivals.append(ready)
        if missing and now >= converter_free:
            held = len(finish) - next_commit
            feasible = [job for job in sorted(missing)
                        if jobs[job][1] <= cut and arrivals[jobs[job][1]] <= now]
            if feasible and held < slots:
                candidate = feasible[0]
                skipped = [job for job in missing if job < candidate]
                permitted = not skipped or (policy != "fifo" and held + 1 < slots)
                if permitted and skipped and policy == "guarded":
                    for job in skipped:
                        lower = max(ready, now)
                        for i in range(cut, jobs[job][1]):
                            lower += plan["duration"][i] * matrix
                            lower += str(i + 1) in plan["reads"]
                        if lower < now + interval:
                            permitted = False
                if permitted:
                    speculative += bool(skipped)
                    needed = max(needed, held + 1)
                    converter_free = now + interval
                    finish[candidate] = now + latency
                    missing.remove(candidate)
                    launches.append([candidate, now])
        now += 1
    assert not missing and next_commit == len(jobs) and needed <= slots
    return dict(**output(completed, plan["targets"], service), launches=launches, speculative=speculative)


def exact_order(plan, order, params, service, winograd=False, prepare=8, inverse=12):
    latency, interval, slots, matrix, mode = params
    positions = {job: k for k, job in enumerate(order)}
    if any(positions[k - slots] >= k for k in range(slots, len(order))):
        return None

    # Commit order follows the original deadlines, while launch order can vary.
    delay, out, incoming, maps = {}, defaultdict(list), {}, {}

    def add(key, parents, op=None):
        delay[key] = 0
        incoming[key] = len(parents)
        maps[key] = op
        for parent, delta in parents:
            out[parent].append((key, delta))

    for cut, count in enumerate(plan["duration"]):
        arrival = ("source", cut)
        source = plan["reads"].get(str(cut))
        if source is not None:
            read_service = lambda value, owner=source: bank(value, owner, mode)
        elif winograd and cut == 0:
            def read_service(value):
                for owner in range(16):
                    value = bank(value, owner, mode)
                return value + prepare
        else:
            read_service = None
        add(arrival, [(("matrix", cut - 1), 0)] if cut else [], read_service)
        add(("matrix", cut), [(arrival, matrix * count)] + [
            (("commit", index), matrix * count)
            for index, (due, _, _, _) in enumerate(plan["jobs"]) if due == cut
        ])

    for job, (deadline, release, _, _) in enumerate(plan["jobs"]):
        position = positions[job]
        launches = [(("source", release), 0)]
        if position:
            launches.append((("launch", order[position - 1]), interval))
        if position >= slots:
            launches.append((("commit", position - slots), 0))
        add(("launch", job), launches)
        commits = [(("launch", job), latency), (("source", deadline), 0)]
        if job:
            commits.append((("commit", job - 1), 0))
        add(("commit", job), commits)

    queue = deque(node for node, count in incoming.items() if not count)
    processed = 0
    while queue:
        node = queue.popleft()
        if maps[node]:
            delay[node] = maps[node](delay[node])
        for successor, lag in out[node]:
            delay[successor] = max(delay[successor], delay[node] + lag)
            incoming[successor] -= 1
            if not incoming[successor]:
                queue.append(successor)
        processed += 1
    if processed != len(incoming):
        return None
    ends = [delay["matrix", cut] for cut in range(len(plan["duration"]))]
    return output(ends, plan["targets"], service, inverse=inverse if winograd else None)["last"]


def exact_examples(plan, params, service, optimum, baseline, chosen, wino):
    jobs = range(len(plan["jobs"]))
    times = (exact_order(plan, order, params, service, wino) for order in permutations(jobs))
    feasible = [time for time in times if time is not None]
    assert feasible
    low = min(feasible)
    assert low <= min(baseline, chosen)
    if wino:
        assert low == baseline
    optimum["plans"] += 1
    optimum["feasible_orders"] += len(feasible)
    optimum["better_than_fifo"] += low < baseline
    optimum["ready_reaches_optimum"] += chosen == low


def verify_case(report, case, spec, service, counts, optimum, examples):
    assert all(report[key] == case[key] for key in ("key", "family", "bits"))
    previous = defaultdict(list)
    for row in case["rows"]:
        previous[tuple(row["parameters"][:5])].append(row["choices"])
    assert len(report["rows"]) == len(previous)
    for row in report["rows"]:
        parameters = row["parameters"]
        baseline = previous.pop(tuple(parameters))
        reference = baseline[0]
        best = {mode: min(item["last"] for path, item in reference.items() if path != "winograd")
                for mode in spec["policies"]}
        assert set(row["choices"]) == set(case["plans"]) - {"winograd"}
        for path, choices in row["choices"].items():
            plan = case["plans"][path]
            horizon = max(reference[path]["last"], *(item["last"] for item in choices.values()))
            ordered = audit_ticks(plan, parameters, service, "fifo", horizon)
            assert all(ordered[key] == reference[path][key] for key in ("last", "first", "matrix"))
            assert not ordered["speculative"]
            assert set(choices) == set(spec["policies"])
            release = [job[1] for job in plan["jobs"]]
            inversion = any(a > b for a, b in zip(release, release[1:]))
            for policy, chosen in choices.items():
                assert chosen == audit_ticks(plan, parameters, service, policy, horizon)
                if not inversion:
                    assert chosen == ordered
                if parameters[2] == 1:
                    assert chosen == ordered
                elapsed = chosen["last"]
                before = ordered["last"]
                target = counts[policy]
                target["comparisons"] += 1
                target["has_release_inversion"] += inversion
                target["speculative"] += chosen["speculative"] > 0
                target["faster"] += elapsed < before
                target["slower"] += elapsed > before
                best[policy] = min(best[policy], elapsed)
                delta = before - elapsed
                for direction, signed in (("saved", delta), ("lost", -delta)):
                    key = f"{policy}/{direction}"
                    if signed > examples.get(key, {}).get("difference", 0):
                        examples[key] = dict(key=case["key"], family=case["family"], path=path,
                                             parameters=parameters, difference=signed,
                                             fifo=ordered, candidate=chosen)
            if parameters == spec["exact_condition"] and len(plan["jobs"]) <= spec["exact_job_limit"]:
                time = min(item["last"] for item in choices.values())
                exact_examples(plan, parameters, service, optimum["im2col"], ordered["last"], time, False)
        if parameters == spec["exact_condition"]:
            plan = case["plans"]["winograd"]
            if len(plan["jobs"]) <= spec["exact_job_limit"]:
                # First input/inverse setting is 8/12 in the frozen grid.
                time = reference["winograd"]["last"]
                exact_examples(plan, parameters, service, optimum["winograd"], time, time, True)
        for previous_row in baseline:
            wino = previous_row["winograd"]["last"]
            original = min(item["last"] for path, item in previous_row.items() if path != "winograd")
            for policy, candidate in best.items():
                counts[policy]["selectable_changes_path_winner"] += candidate < wino < original
    assert not previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    service = json.loads(frozen_path(spec, "timed_protocol").read_bytes())
    with zipfile.ZipFile(frozen_path(spec, "timed_evidence")) as archive:
        frozen = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert frozen["protocol_sha256"] == spec["timed_protocol_sha256"]
    counts = {mode: Counter() for mode in spec["policies"]}
    optimum = {path: Counter() for path in ("im2col", "winograd")}
    examples = {}
    for row, original in zip(report["cases"], frozen["cases"], strict=True):
        verify_case(row, original, spec, service, counts, optimum, examples)
    result = dict(counts=counts, exact_small=optimum, examples=examples)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
