"""Price one reusable service observation across a drained convolution session."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_cohort_service import cohorts
from conv_format_lifetimes import frozen, records
from conv_lifetime_information_budget import catalog, read_inputs


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-scope-of-observation-20261216/protocol.json"


def workload(group):
    return group[0]["key"][0].split("/", 1)[0].split("-", 1)[0], group[0]["family"]


def reusable_catalog(rows, historical, release, scenario):
    available = {}
    for case in historical["cases"]:
        before, free = case["baseline"], case["free"]
        cap, rate = case["cap"], case["rate"]
        if before == free:
            witness = case["result"]["static"]["library"][0]
            options = {(before,)*len(scenario): witness["sequence"]}
        else:
            options = catalog(rows, release["choices"], cap, release["input_slots"], rate, scenario, before)
        assert [min(times[i] for times in options) for i in range(len(scenario))] == case["result"]["optimum"]
        available[cap, tuple(rate)] = before, options
    return available


def certificate(left, right, scenario, prefix, cost):
    left_base, left_plans = left
    right_base, right_plans = right
    baseline = left_base + right_base
    pointwise = [min(times[i] for times in left_plans)+min(times[i] for times in right_plans)
                 for i in range(len(scenario))]
    partitions = [tuple(i for i, (_, notice) in enumerate(scenario) if (notice > 0) == value)
                  for value in (False, True)]
    all_regimes = tuple(range(len(scenario)))
    best_static = None
    choices = [[] for _ in partitions]
    for (first, left_sequence), (second, right_sequence) in product(left_plans.items(), right_plans.items()):
        total = tuple(a+b for a, b in zip(first, second, strict=True))
        margins = tuple(min(baseline-value, left_base-first[i]) if prefix else baseline-value
                        for i, value in enumerate(total))
        regret = tuple(value-pointwise[i] for i, value in enumerate(total))
        if min(margins) >= 0:
            largest = max(regret)
            if best_static is None or largest < best_static["regret"]:
                best_static = dict(regret=largest, left=left_sequence, right=right_sequence)
        for cell, entries in zip(partitions, choices, strict=True):
            slack = min(margins[i] for i in cell)
            if slack >= 0:
                entries.append((slack, max(regret[i] for i in cell), left_sequence, right_sequence))
    assert best_static is not None
    static_regret = best_static["regret"]
    safe_max = min(max(entry[0] for entry in cell) for cell in choices)
    strict_max = min(max(min(slack, static_regret-1-regret) for slack, regret, *_ in cell) for cell in choices)
    perfect_slack = min(min(baseline-pointwise[i], left_base-min(v[i] for v in left_plans)) if prefix
                        else baseline-pointwise[i] for i in all_regimes)

    def paid(at):
        chosen = []
        for options in choices:
            eligible = [entry for entry in options if entry[0] >= at]
            if not eligible:
                return None
            slack, loss, first, second = min(eligible, key=lambda entry: (entry[1], -entry[0]))
            chosen.append(dict(regret=loss+at, left=first, right=second, slack=slack))
        return dict(cost=at, regret=max(item["regret"] for item in chosen), menu=chosen)

    return dict(static=best_static, pointwise=pointwise, safe_max=safe_max,
                strict_max=max(-1, strict_max), perfect_slack=perfect_slack,
                one_slot=paid(cost), partitions=partitions)


def deferred_certificate(left, right, scenario, prefix, cost, static_regret):
    """Choose one unobserved first schedule and acquire the flag before the second."""
    left_base, left_plans = left
    right_base, right_plans = right
    deadline = left_base + right_base
    pointwise = [min(times[i] for times in left_plans)+min(times[i] for times in right_plans)
                 for i in range(len(scenario))]
    right_optimum = [min(times[i] for times in right_plans) for i in range(len(scenario))]
    partitions = [tuple(i for i, (_, notice) in enumerate(scenario) if (notice > 0) == value)
                  for value in (False, True)]
    safe_max = perfect_slack = 0
    strict_max = -1
    paid = None
    for first, left_sequence in left_plans.items():
        if prefix and any(value > left_base for value in first):
            continue
        perfect_slack = max(perfect_slack, min(deadline-a-b for a, b in zip(first, right_optimum, strict=True)))
        cells = [[] for _ in partitions]
        for second, right_sequence in right_plans.items():
            total = tuple(a+b for a, b in zip(first, second, strict=True))
            for cell, options in zip(partitions, cells, strict=True):
                slack = min(deadline-total[i] for i in cell)
                if slack >= 0:
                    options.append((slack, max(total[i]-pointwise[i] for i in cell), right_sequence))
        if not all(cells):
            continue
        safe_max = max(safe_max, min(max(item[0] for item in cell) for cell in cells))
        strict_max = max(strict_max, min(max(min(slack, static_regret-1-loss) for slack, loss, _ in cell)
                                          for cell in cells))
        selected = [[entry for entry in options if entry[0] >= cost] for options in cells]
        if all(selected):
            menu = []
            for options in selected:
                slack, loss, second = min(options, key=lambda entry: (entry[1], -entry[0]))
                menu.append(dict(regret=loss+cost, left=left_sequence, right=second, slack=slack))
            regret = max(item["regret"] for item in menu)
            if paid is None or regret < paid["regret"]:
                paid = dict(cost=cost, regret=regret, menu=menu)
    return dict(safe_max=safe_max, strict_max=strict_max, perfect_slack=perfect_slack, one_slot=paid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    previous = json.loads(frozen(spec, "information_protocol"))
    selected = records(frozen(spec, "information_evidence"))
    assert selected["protocol_sha256"] == spec["information_protocol_sha256"]
    release, prior, parent, tiles = read_inputs(previous)
    groups = cohorts(tiles["cases"], parent["cohort_size"])
    catalogs = []
    for group, row, reference in zip(groups, selected["cohorts"], prior["cohorts"], strict=True):
        assert [tile["key"] for tile in group] == row["keys"] == reference["keys"]
        catalogs.append(reusable_catalog(group, row, release, previous["scenarios"]))
    sessions = []
    for i, first in enumerate(groups):
        for j, second in enumerate(groups):
            if workload(first) != workload(second):
                continue
            cases = []
            for cap, rate in product(release["result_budget_bytes"], parent["rates"]):
                left = catalogs[i][cap, tuple(rate)]
                right = catalogs[j][cap, tuple(rate)]
                options = {name: certificate(left, right, previous["scenarios"], name == "prefix",
                                             spec["query_cost"]) for name in ("aggregate", "prefix")}
                for name, result in options.items():
                    result["deferred"] = deferred_certificate(
                        left, right, previous["scenarios"], name == "prefix",
                        spec["query_cost"], result["static"]["regret"])
                cases.append(dict(cap=cap, rate=rate, baselines=[left[0], right[0]], choices=options))
            sessions.append(dict(first=i, second=j, cases=cases))
    args.output.mkdir(exist_ok=False, parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),
                  keys=[[tile["key"] for tile in group] for group in groups], sessions=sessions)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode()+b"\n", mtime=0))
    print("Computed observation lifetimes for", len(sessions), "ordered sessions", flush=True)


if __name__ == "__main__":
    main()
