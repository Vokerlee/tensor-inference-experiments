"""Optimize offline converter launch permutations with finite staging credit."""

import argparse
import gzip
from hashlib import sha256
from pathlib import Path
import json

from audit_conv_converter_launch_orders import exact_order
from conv_converter_launch_orders import read_timed
from conv_format_lifetimes import frozen, records


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-release-inversion-optima-20261216/protocol.json"


def reverse_orders(size, slots):
    """Enumerate exactly the orders satisfying launch-position cut bounds."""
    result = [0] * size

    def fill(position, remaining):
        if position < 0:
            yield tuple(result)
            return
        for job in sorted(remaining):
            if position <= job + slots - 1:
                result[position] = job
                yield from fill(position - 1, remaining - {job})

    yield from fill(size - 1, set(range(size)))


def distinct_plans(case, limit):
    grouped = {}
    for name, plan in case["plans"].items():
        if name == "winograd" or len(plan["jobs"]) > limit:
            continue
        releases = [job[1] for job in plan["jobs"]]
        if all(a <= b for a, b in zip(releases, releases[1:])):
            continue
        identity = json.dumps(plan, sort_keys=True)
        grouped.setdefault(identity, []).append(name)
    return list(grouped.values())


def evaluate(original, inspected, service, spec):
    fields = ("key", "family", "bits")
    assert all(original[key] == inspected[key] for key in fields)
    alternatives = {tuple(row["parameters"]): row["choices"] for row in inspected["rows"]}
    reference = {tuple(row["parameters"][:5]): row["choices"] for row in original["rows"]}
    outcomes = []
    for names in distinct_plans(original, spec["job_limit"]):
        name = names[0]
        plan = original["plans"][name]
        for params in spec["conditions"]:
            baseline = reference[tuple(params)][name]["last"]
            observed = {label: row["last"] for label, row in alternatives[tuple(params)][name].items()}
            cost, chosen, count, feasible = baseline, tuple(range(len(plan["jobs"]))), 0, 0
            for order in reverse_orders(len(plan["jobs"]), params[2]):
                elapsed = exact_order(plan, order, params, service)
                count += 1
                if elapsed is None:
                    continue
                feasible += 1
                if elapsed < cost:
                    cost, chosen = elapsed, order
            assert feasible and cost <= min(baseline, *observed.values())
            outcomes.append(dict(names=names, parameters=params, ordered=baseline, policies=observed,
                                 exact=cost, launch=list(chosen), candidates=count, feasible=feasible))
    return dict(**{key: original[key] for key in fields}, outcomes=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    parent = json.loads(frozen(spec, "launch_protocol"))
    service, cases = read_timed(parent)
    proof = records(frozen(spec, "launch_evidence"))
    assert proof["protocol_sha256"] == spec["launch_protocol_sha256"]
    result = [evaluate(case, inspected, service, spec)
              for case, inspected in zip(cases, proof["cases"], strict=True)]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cases=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Optimized launch orders for", sum(len(row["outcomes"]) for row in result), "distinct trace/rate pairs",
          flush=True)


if __name__ == "__main__":
    main()
