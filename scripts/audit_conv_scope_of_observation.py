"""Check amortized observation bounds with independent scalar replays."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_conv_cohort_service import frozen_root, rebuild_cohorts
from audit_conv_lifetime_information_budget import enumerate_times
from audit_conv_release_overhead_budgets import old_records, witness_time


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-scope-of-observation-20261216/protocol.json"


def frozen_json(path, digest):
    raw = (ROOT / path).read_bytes()
    assert sha256(raw).hexdigest() == digest
    return json.loads(raw)


def prepare_inputs(spec):
    information = frozen_json(spec["information_protocol"], spec["information_protocol_sha256"])
    overhead = frozen_json(information["overhead_protocol"], information["overhead_protocol_sha256"])
    release, prior, parent = old_records(overhead)
    evidence = ROOT / spec["information_evidence"]
    assert sha256(evidence.read_bytes()).hexdigest() == spec["information_evidence_sha256"]
    with zipfile.ZipFile(evidence) as archive:
        menus = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert menus["protocol_sha256"] == spec["information_protocol_sha256"]
    groups = rebuild_cohorts(frozen_root(parent), parent["cohort_size"])
    catalogs = []
    for group, menu, original in zip(groups, menus["cohorts"], prior["cohorts"], strict=True):
        assert menu["keys"] == original["keys"] == [tile["key"] for tile in group]
        by_layout = {(row["limits"][1], tuple(row["rate"]), row["limits"][2]): row["result"]["best"]
                     for row in original["tested"]}
        cases = {}
        for case in menu["cases"]:
            cap, rate = case["cap"], tuple(case["rate"])
            baseline = min(item["last"] for item in by_layout[cap, rate, "whole"].values())
            free = min(item["last"] for item in by_layout[cap, rate, "both"].values())
            assert (case["baseline"], case["free"]) == (baseline, free)
            values = ({(baseline,)*len(information["scenarios"])} if baseline == free else
                      enumerate_times(group, release, information["scenarios"], case, baseline))
            assert case["result"]["optimum"] == [min(t[i] for t in values) for i in range(len(information["scenarios"]))]
            cases[cap, rate] = baseline, values, case["result"]
        catalogs.append(cases)
    return groups, release, parent, information, catalogs


def regrets_and_margins(a, b, pointwise, baseline, first_deadline):
    finish = tuple(left+right for left, right in zip(a, b, strict=True))
    slack = tuple(baseline-time if first_deadline is None else min(baseline-time, first_deadline-a[i])
                  for i, time in enumerate(finish))
    regret = tuple(time-reference for time, reference in zip(finish, pointwise, strict=True))
    return regret, slack


def check_session(a, b, menus, result, prefix, spec, information, release, cap, rate):
    first_base, first_plans, first_ref = a
    second_base, second_plans, second_ref = b
    pointwise = [p+q for p, q in zip(first_ref["optimum"], second_ref["optimum"], strict=True)]
    assert result["pointwise"] == pointwise
    before = first_base+second_base
    first_deadline = first_base if prefix else None
    alternatives = [regrets_and_margins(x, y, pointwise, before, first_deadline)
                    for x, y in product(first_plans, second_plans)]
    static = min(max(regret) for regret, slack in alternatives if min(slack) >= 0)
    assert result["static"]["regret"] == static

    def witness(entry):
        return [tuple(witness_time(group, entry[name], cap, release["input_slots"], rate, acquire, notice)
                      for acquire, notice in information["scenarios"])
                for group, name in zip(menus, ("left", "right"), strict=True)]

    regret, slack = regrets_and_margins(*witness(result["static"]), pointwise, before, first_deadline)
    assert max(regret) == static and min(slack) >= 0
    cells = [tuple(i for i, (_, notice) in enumerate(information["scenarios"]) if bool(notice) == nonzero)
             for nonzero in (False, True)]
    assert [tuple(cell) for cell in result["partitions"]] == cells

    def feasible(cost, target=None):
        for cell in cells:
            if not any(all(slack[i] >= cost and (target is None or regret[i]+cost <= target)
                           for i in cell) for regret, slack in alternatives):
                return False
        return True

    safe = result["safe_max"]
    assert 0 <= safe and feasible(safe) and not feasible(safe+1)
    strict = result["strict_max"]
    assert strict >= -1
    if strict >= 0:
        assert feasible(strict, static-1)
    assert not feasible(strict+1, static-1)
    perfect = min(before-x for x in pointwise)
    if prefix:
        perfect = min(perfect, first_base-max(first_ref["optimum"]))
    assert result["perfect_slack"] == perfect and safe <= perfect
    cost = spec["query_cost"]
    paid = result["one_slot"]
    if paid is None:
        assert not feasible(cost)
    else:
        assert paid["cost"] == cost and feasible(cost, paid["regret"])
        assert not feasible(cost, paid["regret"]-1)
        assert len(paid["menu"]) == len(cells)
        cell_regrets = []
        for option, cell in zip(paid["menu"], cells, strict=True):
            regret, slack = regrets_and_margins(*witness(option), pointwise, before, first_deadline)
            assert option["slack"] == min(slack[i] for i in cell) >= cost
            assert option["regret"] == max(regret[i]+cost for i in cell)
            cell_regrets.append(option["regret"])
        assert paid["regret"] == max(cell_regrets)
    deferred = result["deferred"]
    viable_first = [first for first in first_plans if not prefix or max(first) <= first_base]

    def deferred_feasible(charge, target=None):
        for first in viable_first:
            alternatives = [regrets_and_margins(first, second, pointwise, before, None)
                            for second in second_plans]
            if all(any(all(room[i] >= charge and (target is None or loss[i]+charge <= target)
                               for i in cell) for loss, room in alternatives) for cell in cells):
                return True
        return False

    safe_delayed = deferred["safe_max"]
    assert deferred_feasible(safe_delayed) and not deferred_feasible(safe_delayed+1)
    strict_delayed = deferred["strict_max"]
    if strict_delayed >= 0:
        assert deferred_feasible(strict_delayed, static-1)
    assert not deferred_feasible(strict_delayed+1, static-1)
    perfect_delayed = max(min(before-first[i]-opt for i, opt in enumerate(second_ref["optimum"]))
                          for first in viable_first)
    assert deferred["perfect_slack"] == perfect_delayed and safe_delayed <= perfect_delayed
    paid_delayed = deferred["one_slot"]
    if paid_delayed is None:
        assert not deferred_feasible(cost)
    else:
        assert paid_delayed["cost"] == cost
        assert deferred_feasible(cost, paid_delayed["regret"])
        assert not deferred_feasible(cost, paid_delayed["regret"]-1)
        assert len(paid_delayed["menu"]) == len(cells)
        assert all(option["left"] == paid_delayed["menu"][0]["left"] for option in paid_delayed["menu"])
        cell_regrets = []
        for option, cell in zip(paid_delayed["menu"], cells, strict=True):
            first, second = witness(option)
            assert not prefix or max(first) <= first_base
            regret, slack = regrets_and_margins(first, second, pointwise, before, None)
            assert option["slack"] == min(slack[i] for i in cell) >= cost
            assert option["regret"] == max(regret[i]+cost for i in cell)
            cell_regrets.append(option["regret"])
        assert paid_delayed["regret"] == max(cell_regrets)

    alone_closed = (first_base-max(first_ref["optimum"]) < cost and
                    second_base-max(second_ref["optimum"]) < cost)
    return dict(static=static, paid=None if paid is None else paid["regret"], safe=safe,
                strict=strict, perfect=perfect, alone_closed=alone_closed,
                deferred_safe=safe_delayed, deferred_strict=strict_delayed,
                deferred_perfect=perfect_delayed,
                deferred_paid=None if paid_delayed is None else paid_delayed["regret"])


def audit(report, groups, catalogs, spec, information, release, parent):
    tags = [(group[0]["key"][0].split("/", 1)[0].split("-", 1)[0], group[0]["family"]) for group in groups]
    expected = {(i, j) for i, a in enumerate(tags) for j, b in enumerate(tags) if a == b}
    observed = set()
    counts = defaultdict(Counter)
    witnesses = {}
    grid = list(product(release["result_budget_bytes"], parent["rates"]))
    reverse = {}
    for pair in report["sessions"]:
        i, j = pair["first"], pair["second"]
        assert (i, j) in expected and (i, j) not in observed
        observed.add((i, j))
        label = "repeat" if i == j else "distinct"
        for case, (cap, rate) in zip(pair["cases"], grid, strict=True):
            assert (case["cap"], case["rate"]) == (cap, rate)
            left, right = catalogs[i][cap, tuple(rate)], catalogs[j][cap, tuple(rate)]
            assert case["baselines"] == [left[0], right[0]]
            result = {}
            for name in ("aggregate", "prefix"):
                result[name] = check_session(left, right, (groups[i], groups[j]), case["choices"][name],
                                             name == "prefix", spec, information, release, cap, rate)
            combined, front = result["aggregate"], result["prefix"]
            assert combined["safe"] >= front["safe"] and combined["perfect"] >= front["perfect"]
            if i == j:
                single = left[0]-max(left[2]["optimum"])
                assert combined["perfect"] == 2*single and front["perfect"] == single
            cell = counts[label]
            cell["sessions"] += 1
            query = spec["query_cost"]
            for name, row in result.items():
                cell[f"{name}_perfect_paid_feasible"] += row["perfect"] >= query
                cell[f"{name}_flag_paid_feasible"] += row["safe"] >= query
                cell[f"{name}_flag_paid_improves"] += row["paid"] is not None and row["paid"] < row["static"]
                cell[f"{name}_deferred_paid_feasible"] += row["deferred_safe"] >= query
                cell[f"{name}_deferred_paid_improves"] += row["deferred_paid"] is not None and row["deferred_paid"] < row["static"]
            assert combined["deferred_safe"] <= combined["safe"]
            cell["deferred_rescues_prefix"] += front["safe"] < query <= front["deferred_safe"]
            benefit = front["deferred_safe"]-front["safe"]
            if benefit > witnesses.get("deferred_rescues_prefix", {"gain": 0})["gain"]:
                witnesses["deferred_rescues_prefix"] = dict(gain=benefit, i=i, j=j, cap=cap, rate=rate,
                                                             baselines=case["baselines"], outcomes=result)
            cell["aggregate_only_feasible"] += combined["safe"] >= query > front["safe"]
            cell["aggregate_feasible_despite_both_independent_closed"] += combined["safe"] >= query and combined["alone_closed"]
            gain = combined["safe"]-front["safe"]
            if gain > witnesses.get("deadline_scope", {"gain": 0})["gain"]:
                witnesses["deadline_scope"] = dict(gain=gain, i=i, j=j, cap=cap, rate=rate,
                                                   baselines=case["baselines"], outcomes=result)
            reverse[i, j, cap, tuple(rate)] = result
    assert observed == expected
    for (i, j, cap, rate), result in reverse.items():
        mirrored = reverse[j, i, cap, rate]
        fields = ("static", "paid", "safe", "strict", "perfect", "alone_closed")
        assert all(result["aggregate"][field] == mirrored["aggregate"][field] for field in fields)
        if i != j:
            counts["distinct"]["prefix_rescued_by_swap"] += (result["prefix"]["safe"] < spec["query_cost"] <=
                                                              mirrored["prefix"]["safe"])
    return dict(counts={name: dict(value) for name, value in counts.items()}, witnesses=witnesses,
                cohorts=len(groups), settings=len(reverse))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    groups, release, parent, information, catalogs = prepare_inputs(spec)
    assert report["keys"] == [[row["key"] for row in group] for group in groups]
    result = audit(report, groups, catalogs, spec, information, release, parent)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
