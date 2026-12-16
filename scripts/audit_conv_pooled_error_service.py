"""Verify numerical menu validity and cohort service by independent graph enumeration."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from math import lcm
from pathlib import Path
import zipfile

from audit_conv_cohort_service import frozen_root, rebuild_cohorts
from audit_conv_result_release_granularity import timing_graph
from conv_format_lifetimes import lifetime, requests
from conv_timed_format_service import direct_plan, winograd_plan

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-pooled-error-service-20261216/protocol.json"
BUDGETS = ("local", "prefix", "pooled")


def checked(spec, name):
    path = ROOT / spec[name]
    assert sha256(path.read_bytes()).hexdigest() == spec[name+"_sha256"]
    return path


def json_in(path, filename):
    with zipfile.ZipFile(path) as box:
        return json.loads(gzip.decompress(box.read(filename)))


def archives(spec):
    numeric = json.loads(checked(spec, "numeric_protocol").read_bytes())
    shared_spatial = json_in(checked(spec, "spatial_evidence"), "summary.json.gz")
    assert shared_spatial["protocol_sha256"] == spec["numeric_protocol_sha256"]
    box = json.loads(checked(numeric, "box_protocol").read_bytes())
    continuous = json_in(checked(numeric, "box_evidence"), "certificates.json.gz")
    assert continuous["protocol_sha256"] == numeric["box_protocol_sha256"]
    prepared_proto = json.loads(checked(box, "joint_protocol").read_bytes())
    prepared = json_in(checked(box, "joint_evidence"), "summary.json.gz")
    assert prepared["protocol_sha256"] == box["joint_protocol_sha256"]
    original = json_in(checked(prepared_proto, "parent"), "cases.json.gz")
    assert original["protocol_sha256"] == prepared_proto["source_sha256"]
    assert numeric["direction_denominator"] == prepared_proto["direction_denominator"] == 4
    lookup = {}
    for orig, prep, spatial, tight in zip(original["cases"], prepared["cases"], shared_spatial["cases"],
                                         continuous["certificates"], strict=True):
        fields = ("key", "family", "path", "bits")
        assert all(orig[field] == prep[field] == spatial[field] for field in fields)
        if orig["bits"] != 8:
            continue
        key = tuple(orig["key"]), orig["family"], orig["path"]
        scale = next(view for view in prep["views"] if view["group"] == 32)
        certified = defaultdict(list)
        measured = {}
        for point in scale["stats"]:
            if point["receiver"] == "relu":
                certified[point["prefix"]].append(Fraction(point["bounds"][2], 4))
                measured[point["prefix"]] = Fraction(point["bounds"][3], 4)
        for receiver, count, bound in spatial["bounds"]:
            if receiver == "relu":
                certified[count].append(Fraction(bound, 4))
        for point in tight:
            if point["receiver"] == "relu" and "bound" in point:
                certified[point["prefix"]].append(Fraction(*point["bound"]))
        normalized = {count: min(options)/orig["amplitude"] for count, options in certified.items()}
        actual = {count: value/orig["amplitude"] for count, value in measured.items()}
        assert all(normalized[k] >= actual[k] >= 0 for k in actual)
        lookup[key] = orig["order"], normalized, actual
    return lookup


def menu_for(tile, observed, lookup, spec):
    available = {}
    for path in ("im2col", "winograd"):
        order, accepted, actual = lookup[tuple(tile["key"]), tile["family"], path]
        plans = {}
        for prefix, error in accepted.items():
            if error > Fraction(1, 32):
                continue
            if path == "winograd":
                plans[prefix] = winograd_plan(order, prefix)
                continue
            masks = [0]*4
            for index in order[:prefix]:
                site, tap = divmod(index, 9)
                masks[site] |= 1 << tap
            capacity = spec["input_budget_bytes"]
            sequence = requests("site-major", masks, None)
            footprint = lifetime(sequence, "first-use", 512, 258)
            if max(footprint["baseline"]) <= capacity:
                plans[prefix] = direct_plan(masks, None, capacity)
        chosen = {0}
        for denominator in spec["prefix_budget_denominators"]:
            if denominator:
                chosen.add(max(k for k in plans if accepted[k] <= Fraction(1, denominator)))
        for k in chosen:
            available[path, k] = accepted[k], actual[k], plans[k]
    assert set(available) == {(row["path"], row["prefix"]) for row in observed}
    assert len(available) == len(observed)
    result = []
    for row in observed:
        key = row["path"], row["prefix"]
        bound, actual, explicit = available[key]
        assert Fraction(*row["bound"]) == bound and Fraction(*row["realized"]) == actual
        assert [row["path"], explicit["duration"], [item[0] for item in explicit["jobs"]], explicit["targets"]] == row["plan"]
        result.append((row["path"], explicit, bound))
    return result


def mode_family(plans):
    modes = {path for path, _ in plans}
    return "mixed" if len(modes) > 1 else next(iter(modes))


def enumerate_setting(menus, setting, spec):
    quota = spec["common_budget_denominator"]
    scale = lcm(quota, *(bound.denominator for menu in menus for _, _, bound in menu))
    target = scale//quota
    costs = [[int(bound*scale) for _, _, bound in menu] for menu in menus]
    readouts = [[dict() for _ in BUDGETS] for _ in spec["readout_weights"]]
    witness_matches = [[set() for _ in BUDGETS] for _ in spec["readout_weights"]]
    checked = 0
    domains = [range(len(menu)) for menu in menus]
    for combination in product(*domains):
        errors = [costs[i][index] for i, index in enumerate(combination)]
        local = max(errors) <= target
        active = []
        for weights in spec["readout_weights"]:
            delta = 0
            prefix = True
            for weight, value in zip(weights, errors, strict=True):
                delta += weight*(value-target)
                prefix &= delta <= 0
            active.append((local, prefix, delta <= 0))
        if not any(row[-1] for row in active):
            continue
        selected = [(menu[i][0], menu[i][1]) for menu, i in zip(menus, combination, strict=True)]
        times = timing_graph(selected, (spec["input_slots"], spec["result_budget_bytes"], setting["layout"]),
                             setting["rate"])
        endpoint = times[-1][-1]
        family = mode_family(selected)
        checked += 1
        for w, tests in enumerate(active):
            for index, valid in enumerate(tests):
                if not valid:
                    continue
                found = readouts[w][index]
                found[family] = min(found.get(family, endpoint), endpoint)
                witness = setting["result"]["by_readout"][w][BUDGETS[index]][family]
                if witness["selection"] == list(combination):
                    assert witness["last"] == endpoint
                    witness_matches[w][index].add(family)
    assert checked == setting["result"]["checked"]
    for w, row in enumerate(readouts):
        for index, policy in enumerate(BUDGETS):
            claimed = setting["result"]["by_readout"][w][policy]
            assert row[index] == {key: item["last"] for key, item in claimed.items()}
            assert witness_matches[w][index] == set(claimed)
    return readouts, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    parent = json.loads(checked(spec, "cohort_protocol").read_bytes())
    groups = rebuild_cohorts(frozen_root(parent), parent["cohort_size"])
    lookup = archives(spec)
    counts, totals, witnesses = Counter(), defaultdict(Counter), {}
    settings = list(product(parent["rates"], spec["layouts"]))
    for record, group in zip(report["cohorts"], groups, strict=True):
        assert record["keys"] == [tile["key"] for tile in group] and record["family"] == group[0]["family"]
        menus = [menu_for(tile, observed, lookup, spec) for tile, observed in zip(group, record["menu"], strict=True)]
        for observed, (rate, layout) in zip(record["settings"], settings, strict=True):
            assert (observed["rate"], observed["layout"]) == (rate, layout)
            readout, enumerated = enumerate_setting(menus, observed, spec)
            counts["service_settings"] += 1
            counts["timed_sequences"] += enumerated
            for index, (weights, (local, prefix, pooled)) in enumerate(zip(spec["readout_weights"], readout, strict=True)):
                a, b, c = (min(values.values()) for values in (local, prefix, pooled))
                assert a >= b >= c
                stats = totals[layout]
                stats["readout_settings"] += 1
                stats["prefix_earlier"] += b < a
                stats["pooled_earlier"] += c < a
                stats["pooled_beats_prefix"] += c < b
                left_winners = {path for path, score in local.items() if score == a}
                pooled_winners = {path for path, score in pooled.items() if score == c}
                stats["winner_disjoint"] += not bool(left_winners & pooled_winners)
                delta = a-c
                if delta > witnesses.get(layout, {"difference": 0})["difference"]:
                    selected = observed["result"]["by_readout"][index]["pooled"]
                    best = min(selected.items(), key=lambda item: item[1]["last"])
                    errors = [record["menu"][i][j]["bound"] for i, j in enumerate(best[1]["selection"])]
                    witnesses[layout] = dict(difference=delta, times=[a,b,c], keys=record["keys"],
                                             family=record["family"], weights=weights, rate=rate,
                                             local=local, pooled=pooled, picked=best[0], bounds=errors)
    result = dict(counts=dict(counts), layouts={key: dict(value) for key,value in totals.items()},
                  cohorts=len(groups), witnesses=witnesses)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
