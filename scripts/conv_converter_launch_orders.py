"""Replay causal converter arbitration without changing commit order."""

import argparse
import gzip
from hashlib import sha256
import json
from io import BytesIO
import zipfile
from pathlib import Path

from conv_format_lifetimes import frozen
from conv_timed_format_service import bank_arrival


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-converter-launch-orders-20261216/protocol.json"


def read_timed(spec):
    source = json.loads(frozen(spec, "timed_protocol"))
    with zipfile.ZipFile(BytesIO(frozen(spec, "timed_evidence"))) as box:
        summary = json.loads(gzip.decompress(box.read("summary.json.gz")))
    assert summary["protocol_sha256"] == spec["timed_protocol_sha256"]
    return source, summary["cases"]


def returned(matrix_ends, targets, timing):
    transfer = receiver = 0
    ready = []
    for target in targets:
        transfer = max(matrix_ends[target], transfer) + timing["return_service"]
        receiver = max(receiver, transfer) + timing["receiver_service"]
        ready.append(receiver)
    return ready[0], ready[-1]


def choose(unstarted, plan, arrived, cut, now, slots, active, interval, matrix, policy):
    if not unstarted or active >= slots:
        return None
    jobs = plan["jobs"]
    ready = next((index for index in unstarted
                  if jobs[index][1] <= cut and arrived[jobs[index][1]] <= now), None)
    if ready is None or ready == unstarted[0]:
        return ready
    if active + 1 >= slots:
        return None
    if policy == "guarded":
        for earlier in unstarted:
            if earlier >= ready:
                break
            release = jobs[earlier][1]
            lower = max(now, arrived[cut]) + matrix * sum(plan["duration"][cut:release])
            lower += sum(str(i) in plan["reads"] for i in range(cut + 1, release + 1))
            if lower < now + interval:
                return None
    return ready


def event_sim(plan, params, service, policy):
    latency, interval, slots, matrix, mode = params
    jobs = plan["jobs"]
    source_at = {int(cut): owner for cut, owner in plan["reads"].items()}

    def arrive(cut, dependency):
        return bank_arrival(dependency, source_at[cut], mode) if cut in source_at else dependency

    now = cut = commit = next_launch = active = speculative = 0
    arrived = [arrive(cut, 0)]
    unstarted = list(range(len(jobs)))
    launches, finish, ends = [], {}, []
    while cut < len(plan["duration"]):
        progress = True
        while progress:
            progress = False
            if arrived[cut] <= now:
                while commit < len(jobs) and jobs[commit][0] == cut and finish.get(commit, now + 1) <= now:
                    commit += 1
                    active -= 1
                    progress = True
                if commit == len(jobs) or jobs[commit][0] > cut:
                    ends.append(now + matrix * plan["duration"][cut])
                    cut += 1
                    if cut == len(plan["duration"]):
                        break
                    arrived.append(arrive(cut, ends[-1]))
                    progress = True
            if now >= next_launch:
                job = choose(unstarted, plan, arrived, cut, now, slots, active, interval, matrix, policy)
                if job is not None:
                    speculative += job != unstarted[0]
                    unstarted.remove(job)
                    finish[job] = now + latency
                    next_launch = now + interval
                    active += 1
                    launches.append([job, now])
                    progress = True
        if cut < len(plan["duration"]):
            events = [value for value in (arrived[cut], next_launch, finish.get(commit, 0)) if value > now]
            assert events, (cut, commit, launches, active)
            now = min(events)
    assert not unstarted and not active
    first, last = returned(ends, plan["targets"], service)
    return dict(first=first, last=last, matrix=ends[-1], launches=launches, speculative=speculative)


def evaluate(case, spec, service):
    # The direct paths do not depend on Winograd prepare/inverse settings.
    unique = {}
    for row in case["rows"]:
        key = tuple(row["parameters"][:5])
        if key not in unique:
            unique[key] = row["choices"]
    result = []
    for parameters in unique:
        choices = {}
        for path, plan in case["plans"].items():
            if path == "winograd":
                continue
            policies = {name: event_sim(plan, parameters, service, name) for name in spec["policies"]}
            choices[path] = policies
        result.append(dict(parameters=list(parameters), choices=choices))
    return dict(**{key: case[key] for key in ("key", "family", "bits")}, rows=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    service, cases = read_timed(spec)
    result = [evaluate(case, spec, service) for case in cases]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cases=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Simulated ready-first conversion on {len(result)} frozen tile plans", flush=True)


if __name__ == "__main__":
    main()
