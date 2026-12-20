"""Price the reuse of an already computed wide accumulator at Wan suffix cuts."""

import argparse
from collections import defaultdict
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from compare_wan_observer_value import ROOT, decision, input_records, measure
from learned_wan_receiver_admission import PROTOCOL, issue_immediately, view_order


ARCHIVE = ROOT / "reports/statistics/2026-12-17-learned-wan-receiver-admission/evidence.zip"
CONTRACTS = {"local": (256, ("local",)), "sum": (256, ("sum",)),
             "difference": (32, ("difference",)), "all": (32, ("local", "sum", "difference"))}
PREFIXES = (0, 9, 15, 21)
EXPORTS = (2, 6)


def mask_key(mask):
    return ",".join(map(str, mask))


def feasible(metrics, readers, divisor, truth=False):
    error, anchor = ("truth", "amplitude") if truth else ("bound", "anchor")
    return all(metrics[name][error] * divisor <= metrics[name][anchor] for name in readers)


def sites(learned, directional, call_layers):
    counterpart = {(c["call"], c["temporal_pair"], c["position"]): c for c in directional["cases"]}
    by_site = defaultdict(list)
    named_layers = defaultdict(set)
    for case in learned["cases"]:
        key = case["call"], case["temporal_pair"], case["position"]
        other = counterpart.pop(key)
        layer = call_layers[case["call"]]
        assert layer == other["layer"]
        named_layers[layer].add(case["layer"])
        by_site[layer, *key[1:]].append((case, other))
    assert all(len(names) == 1 for names in named_layers.values())
    assert len(set.union(*named_layers.values())) == len(named_layers)
    assert not counterpart and len(by_site) == 12
    assert all(len(group) == 2 for group in by_site.values())
    return by_site


def measurements(case, other, calendars):
    exact = {name: row["metrics"] for name, row in other["quality"]["shared/0"].items()}
    prefix_rows = {}
    for profile in calendars:
        rows = {mask_key(row["selected"]): row for row in case["prefix_choices"][profile]}
        assert "" in rows and all(row["allowed"] for row in rows.values())
        prefix_rows[profile] = rows
        for name, row in rows.items():
            earlier = exact.setdefault(name, row["without_prefix"])
            assert row["without_prefix"] == earlier
            assert all((m["truth"], m["amplitude"]) ==
                       (earlier[key]["truth"], earlier[key]["amplitude"])
                       for key, m in row["metrics"].items())
    return exact, prefix_rows


def compare(group, calendars, order, baseline):
    matched = [measurements(case, other, calendars) for case, other in group]
    common = set(matched[0][0])
    for exact, _ in matched[1:]:
        common.intersection_update(exact)
    free = measure(order, baseline, common)
    summaries = {}
    for label, (divisor, readers) in CONTRACTS.items():
        legal = [{name for name in common
                  if feasible(exact[name], readers, divisor, truth=True)}
                 for exact, _ in matched]
        static = decision(free, set.intersection(*legal).__contains__)
        profiles = {}
        for profile in calendars:
            totals = defaultdict(int)
            changes = defaultdict(int)
            choices = []
            for (exact, rows_by_profile), admissible in zip(matched, legal, strict=True):
                rows = rows_by_profile[profile]
                changes["bounds"] += sum(
                    any(row["metrics"][key] != exact[name][key] for key in readers)
                    for name, row in rows.items()
                )
                picked = {"oracle": decision(rows, admissible.__contains__)}
                for field in ("metrics", "without_prefix"):
                    picked[field] = decision(rows, lambda name: not name or
                                             feasible(rows[name][field], readers, divisor))
                    assert picked[field]["mask"] in admissible
                for field, selected in picked.items():
                    totals[field] += selected["finish"]
                changes["choices"] += int(picked["metrics"]["mask"] != picked["without_prefix"]["mask"])
                choices.append({field: selected["mask"] for field, selected in picked.items()})
            profiles[profile] = dict(ticks=dict(totals), changes=dict(changes), choices=choices)
        summaries[label] = dict(static_twice=2 * static["finish"], static_mask=static["mask"],
                                profiles=profiles)
    return summaries


def run():
    with ZipFile(ARCHIVE) as archive:
        learned = json.loads(decompress(archive.read("cases.json.gz")))
    assert learned["protocol_sha256"] == sha256(PROTOCOL.read_bytes()).hexdigest()
    call_layers = {call: layer for layer, call in json.loads(PROTOCOL.read_bytes())["pairs"]}
    directional = input_records()
    order = view_order()
    baseline = issue_immediately(range(1, len(order) + 1), [2] * len(order))
    half = len(order) // 2
    profiles = [f"65536/32/dyadic/{prefix}/{export}/0"
                for prefix in PREFIXES for export in (EXPORTS if prefix else EXPORTS[:1])]
    calendars = {profile: learned["prefix_calendars"][profile] for profile in profiles}
    details = []
    for site, group in sorted(sites(learned, directional, call_layers).items()):
        result = compare(group, calendars, order, baseline)
        details.append(dict(site=site, calls=[case["call"] for case, _ in group], result=result))
    summary = {}
    for label in CONTRACTS:
        records = [row["result"][label] for row in details]
        summary[label] = {"static": sum(r["static_twice"] for r in records), "profiles": {}}
        for profile in profiles:
            rows = [r["profiles"][profile] for r in records]
            summary[label]["profiles"][profile] = {
                "ticks": {field: sum(row["ticks"][field] for row in rows)
                          for field in ("metrics", "without_prefix", "oracle")},
                "with_static_bypass": {field: sum(min(row["ticks"][field], r["static_twice"])
                                                   for row, r in zip(rows, records, strict=True))
                                       for field in ("metrics", "without_prefix", "oracle")},
                "changed_bounds": sum(row["changes"]["bounds"] for row in rows),
                "changed_choices": sum(row["changes"]["choices"] for row in rows),
            }
    for profile, calendar in calendars.items():
        count = calendar["prefix"]
        if count:
            assert calendar["prefix_ready"] == baseline[half + count - 1] + 2 + int(profile.split("/")[-2])
        calendar["completed_right_packets_at_gate"] = sum(
            tick + 2 <= calendar["gate"] for tick in baseline[half:]
        )
        calendar["eligible_right_packets"] = sum(tick - 1 >= calendar["gate"] for tick in baseline[half:])
        calendar["max_narrow_mask"] = max(len(row["selected"]) for row in learned["cases"][0]["prefix_choices"][profile])
    return dict(learned_sha256=sha256(ARCHIVE.read_bytes()).hexdigest(),
                calendars=calendars, summary=summary, sites=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
