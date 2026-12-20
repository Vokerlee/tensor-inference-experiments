"""Measure the value of a format observation within matched Wan graph cuts."""

import argparse
from collections import defaultdict
from gzip import decompress
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

from learned_wan_receiver_admission import issue_immediately, schedule, view_order


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-17-directional-wan-observer/evidence.zip"
PROTOCOL = ROOT / "data/directional-wan-observer-20261217/protocol.json"
READERS = ("local", "sum", "difference", "all")
TOLERANCES = (512, 256, 128, 64, 32)
CAPACITY = 65536
DIAGNOSTICS = ("exact_anchor", "exact_pre_error", "exact_pre_error_and_anchor", "exact_receiver_error")


def input_records():
    with ZipFile(PARENT) as archive:
        result = json.loads(decompress(archive.read("cases.json.gz")))
    assert result["protocol_sha256"] == sha256(PROTOCOL.read_bytes()).hexdigest()
    assert len(result["cases"]) == 24
    return result


def qualities(case, method, mask, reader):
    metric = case["quality"][method.removesuffix("/linked")][mask]
    selected = READERS[:3] if reader == "all" else (reader,)
    return [metric["linked"] if method.endswith("/linked") and name == "difference"
            else metric["metrics"][name] for name in selected]


def certified(case, method, mask, reader, divisor):
    return not mask or all(m["bound"] * divisor <= m["anchor"]
                           for m in qualities(case, method, mask, reader))


def diagnostic(case, method, mask, reader, divisor, kind):
    if not mask:
        return True
    stats = qualities(case, method, mask, reader)
    if kind in ("exact_pre_error", "exact_pre_error_and_anchor"):
        by_reader = case["quality"][method.removesuffix("/linked")][mask]["known_component"]
        selected = READERS[:3] if reader == "all" else (reader,)
        stats = [by_reader[name] for name in selected]
    error = "truth" if kind == "exact_receiver_error" else "bound"
    normalizer = "amplitude" if kind in ("exact_anchor", "exact_pre_error_and_anchor") else "anchor"
    return all(m[error] * divisor <= m[normalizer] for m in stats)


def exact(case, mask, reader, divisor):
    return all(m["truth"] * divisor <= m["amplitude"]
               for m in qualities(case, "shared/0", mask, reader))


def measure(order, baseline, masks):
    return {text: schedule(order, tuple(map(int, text.split(","))) if text else (),
                           0, baseline, 0, [], CAPACITY) for text in masks}


def decision(menu, feasible):
    return min((dict(mask=key, **row) for key, row in menu.items() if row["allowed"] and feasible(key)),
               key=lambda v: (v["finish"], v["bytes"], v["peak"], v["mask"]))


def identities(case):
    return {name: case[name] for name in ("layer", "temporal_pair", "position", "call")}


def compare(cases, free, paid, reader, divisor):
    choices = [{m for m, row in free.items() if row["allowed"] and exact(c, m, reader, divisor)}
               for c in cases]
    assert all("" in available for available in choices)
    common = set.intersection(*choices)
    static = decision(free, common.__contains__)
    oracle = [decision(free, available.__contains__) for available in choices]
    widest = free[""]["finish"]
    separating = []
    one_sided = 0
    for i, j in combinations(range(len(cases)), 2):
        limit = max(oracle[i]["finish"], oracle[j]["finish"])
        one_sided += (oracle[i]["finish"] < widest) != (oracle[j]["finish"] < widest)
        admissible = [sorted(m for m in choices[k] if free[m]["finish"] <= limit) for k in (i, j)]
        earliest_common = min(free[m]["finish"] for m in choices[i] & choices[j])
        if earliest_common > limit:
            separating.append(dict(left=identities(cases[i]), right=identities(cases[j]),
                                   limit=limit, first_common_tick=earliest_common, masks=admissible))
    # Price only guards that were already measured under the original port and state model.
    profiles = []
    best_diagnostics = {}
    for label, calendar in paid.items():
        if not calendar["choices"][""]["allowed"]:
            continue
        fields = label.split("/")
        certificate = "/".join(fields[:2]) + ("/linked" if fields[-1] == "linked" else "")
        chosen = []
        physically = []
        for c, available in zip(cases, choices, strict=True):
            record = decision(calendar["choices"], lambda m: certified(c, certificate, m, reader, divisor))
            assert record["mask"] in available
            chosen.append(record)
            physically.append(decision(calendar["choices"], available.__contains__))
        profiles.append(dict(profile=label, paid=chosen, oracle_after_payment=physically, gate=calendar["gate"]))
        for probe in DIAGNOSTICS:
            hypothetical = [decision(calendar["choices"],
                                     lambda m: diagnostic(c, certificate, m, reader, divisor, probe))
                            for c in cases]
            assert all(pick["mask"] in allowed for pick, allowed in zip(hypothetical, choices, strict=True))
            ticks = sum(pick["finish"] for pick in hypothetical)
            if probe not in best_diagnostics or ticks < best_diagnostics[probe]["ticks"]:
                best_diagnostics[probe] = dict(ticks=ticks, profile=label, masks=[p["mask"] for p in hypothetical])

    best_paid = min(profiles, key=lambda p: sum(c["finish"] for c in p["paid"]))
    best_physical = min(profiles, key=lambda p: sum(c["finish"] for c in p["oracle_after_payment"]))
    return dict(cases=[identities(c) for c in cases], reader=reader, divisor=divisor,
                static=static, oracle=oracle, raw=widest, choices=[sorted(s) for s in choices],
                separations=separating, one_sided_pairs=one_sided, best_paid=best_paid, best_physical_oracle=best_physical, best_diagnostics=best_diagnostics)


def summarize(groups):
    by_receiver = {}
    for reader in READERS:
        values = [g for g in groups if g["reader"] == reader]
        by_receiver[reader] = {}
        for divisor in TOLERANCES:
            records = [g for g in values if g["divisor"] == divisor]
            static = sum(g["static"]["finish"] * len(g["cases"]) for g in records)
            oracle = sum(c["finish"] for g in records for c in g["oracle"])
            paid = sum(min(g["static"]["finish"] * len(g["cases"]),
                           sum(c["finish"] for c in g["best_paid"]["paid"])) for g in records)
            paid_oracle = sum(min(g["static"]["finish"] * len(g["cases"]),
                                  sum(c["finish"] for c in g["best_physical_oracle"]["oracle_after_payment"]))
                              for g in records)
            splits = [s for g in records for s in g["separations"]]
            by_receiver[reader][str(divisor)] = dict(
                static=static, oracle=oracle, paid=paid, paid_oracle=paid_oracle,
                split_pairs=len(splits), one_sided_pairs=sum(g["one_sided_pairs"] for g in records),
                diagnostics={probe: sum(min(g["static"]["finish"] * len(g["cases"]),
                                            g["best_diagnostics"][probe]["ticks"]) for g in records)
                             for probe in DIAGNOSTICS},
            )
    return by_receiver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = input_records()
    order = view_order()
    baseline = issue_immediately(range(1, len(order) + 1), [2] * len(order))
    detail = {}
    for specialize in (False, True):
        signatures = defaultdict(list)
        for c in evidence["cases"]:
            key = (c["layer"], c["temporal_pair"], c["position"]) if specialize else (c["layer"],)
            signatures[key].append(c)
        results = []
        for key, group in signatures.items():
            shared = set.intersection(*(set(c["quality"]["shared/0"]) for c in group))
            free = measure(order, baseline, shared)
            paid = evidence["calendars"][str(key[0])]
            for reader in READERS:
                for divisor in TOLERANCES:
                    results.append(compare(group, free, paid, reader, divisor))
        detail["per_site" if specialize else "per_layer"] = dict(groups=results, summary=summarize(results))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(parent_sha256=sha256(PARENT.read_bytes()).hexdigest(), **detail),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
