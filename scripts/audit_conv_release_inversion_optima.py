"""Check exact release-inversion optima by forward credit search and event replay."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from audit_conv_converter_launch_orders import bank, frozen_path, output


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-release-inversion-optima-20261216/protocol.json"


def archived(spec, field, identity):
    with zipfile.ZipFile(frozen_path(spec, field)) as blob:
        data = json.loads(gzip.decompress(blob.read("summary.json.gz")))
    assert data["protocol_sha256"] == identity
    return data["cases"]


def forward_orders(size, slots):
    path = []

    def step(pending):
        if not pending:
            yield tuple(path)
            return
        cut = len(path) - slots + 1
        for job in (cut,) if cut in pending and len(pending) > 1 else sorted(pending):
            path.append(job)
            yield from step(pending - {job})
            path.pop()

    yield from step(set(range(size)))


def replay(plan, order, params, service, ceiling):
    latency, interval, slots, matrix, mode = params
    jobs = plan["jobs"]
    start, committed, entered, gate = 0, 0, 0, 0
    ready = bank(0, plan["reads"]["0"], mode)
    arrivals, endings, q_finish = [ready], [], {}
    prior_finish = 0
    while entered < len(plan["duration"]):
        if ready <= prior_finish:
            while committed in q_finish and q_finish[committed] <= prior_finish and jobs[committed][0] == entered:
                committed += 1
            if committed == len(jobs) or jobs[committed][0] > entered:
                endings.append(prior_finish + matrix * plan["duration"][entered])
                entered += 1
                if entered == len(plan["duration"]):
                    return output(endings, plan["targets"], service)["last"]
                owner = plan["reads"].get(str(entered))
                ready = endings[-1] if owner is None else bank(endings[-1], owner, mode)
                arrivals.append(ready)
        def earliest_launch():
            if start < len(order) and start - committed < slots:
                release = jobs[order[start]][1]
                if release <= entered:
                    return max(gate, arrivals[release], prior_finish)
            return -1

        if earliest_launch() == prior_finish:
            job = order[start]
            q_finish[job] = prior_finish + latency
            gate = prior_finish + interval
            start += 1
        future = (ready, q_finish.get(committed, 0), earliest_launch())
        potential = [tick for tick in future if tick > prior_finish]
        if not potential:
            return None
        prior_finish = min(potential)
        if prior_finish >= ceiling:
            return None
    raise AssertionError("event replay did not finish")


def audit(spec, report, policy, service, timed):
    counts, witnesses = Counter(), {}
    for row, alternative, case in zip(report["cases"], policy, timed, strict=True):
        assert all(row[field] == alternative[field] == case[field] for field in ("key", "bits", "family"))
        wanted = {}
        for name, plan in case["plans"].items():
            releases = [job[1] for job in plan["jobs"]]
            inversion = any(a > b for a, b in zip(releases, releases[1:]))
            if name != "winograd" and inversion and len(releases) <= spec["job_limit"]:
                wanted.setdefault(json.dumps(plan, sort_keys=True), []).append(name)
        observed = {tuple(item["parameters"]): item["choices"] for item in alternative["rows"]}
        baseline = {tuple(item["parameters"][:5]): item["choices"] for item in case["rows"]}
        required = {(tuple(group), tuple(params)) for group in wanted.values() for params in spec["conditions"]}
        for proven in row["outcomes"]:
            params = tuple(proven["parameters"])
            required.remove((tuple(proven["names"]), params))
            name = proven["names"][0]
            before = baseline[params][name]["last"]
            causal = {label: result["last"] for label, result in observed[params][name].items()}
            assert proven["ordered"] == before and proven["policies"] == causal
            plan = case["plans"][name]
            jobs = list(range(len(plan["jobs"])))
            assert sorted(proven["launch"]) == jobs
            for position, job in enumerate(proven["launch"]):
                assert position <= job + params[2] - 1
            target = proven["exact"]
            assert replay(plan, proven["launch"], params, service, target + 1) == target
            total, feasible = 0, 0
            for order in forward_orders(len(jobs), params[2]):
                total += 1
                time = replay(plan, order, params, service, 10**9)
                if time is not None:
                    feasible += 1
                    assert time >= target
            assert total == proven["candidates"] and feasible == proven["feasible"]
            counts["distinct_trace_rate_pairs"] += 1
            counts["credit_compatible_orders"] += total
            counts["feasible_orders"] += feasible
            counts["exact_faster_than_ordered"] += target < before
            counts["exact_faster_than_both_causal"] += target < min(causal.values())
            counts["ordered_attains_optimum"] += target == before
            counts["guarded_attains_optimum"] += target == causal["guarded"]
            counts["ready_attains_optimum"] += target == causal["ready"]
            facts = {"key": case["key"], "family": case["family"], **proven}
            for mode, gap in (("ordered", before - target),
                              ("best_causal", min(causal.values(), default=before) - target),
                              ("guarded", causal["guarded"] - target)):
                if gap > witnesses.get(mode, {}).get("gap", 0):
                    witnesses[mode] = dict(facts, gap=gap)
        assert not required
    return dict(counts=dict(counts), witness=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    launch = json.loads(frozen_path(spec, "launch_protocol").read_text())
    policy = archived(spec, "launch_evidence", spec["launch_protocol_sha256"])
    service = json.loads(frozen_path(launch, "timed_protocol").read_text())
    timed = archived(launch, "timed_evidence", launch["timed_protocol_sha256"])
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    result = audit(spec, report, policy, service, timed)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
