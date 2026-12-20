"""Price a causal Wan format hint from the existing cache-depth descriptor."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from compare_wan_observer_value import CAPACITY, PARENT, decision, input_records, measure
from learned_wan_receiver_admission import (
    PROTOCOL, files, issue_immediately, packets, receive, schedule, true_cut, view_order, wan_sources, wan_weights,
)


CONTRACTS = (("local", 256), ("all", 32))
LAYERS = (14, 17, 18)
CONTROL_BYTES = 32
CONTROL_TICKS = 1


def mask_indices(mask):
    return tuple(map(int, mask.split(","))) if mask else ()


def exact_metrics(rows, mask, unit, floor, left):
    right = receive(rows[1], tuple(i - len(rows[0]) for i in mask_indices(mask)), unit)
    reference = left[0], right[0]
    finite = left[1], right[1]
    result = {}
    for reader in ("local", "sum", "difference"):
        a = true_cut(reference, reader)
        b = true_cut(finite, reader)
        result[reader] = dict(truth=max(abs(x - y) for x, y in zip(a, b, strict=True)),
                              amplitude=max(floor, max(map(abs, a))))
    return result


def pack_quality(layer):
    spec = json.loads(PROTOCOL.read_bytes())
    raw = files(spec)
    report = json.loads(gzip.decompress(raw[spec["capture"] + "/report.json.gz"]))
    weight_report = json.loads(gzip.decompress(raw[spec["weights"] + "/report.json.gz"]))
    weight_path = f'{spec["weights"]}/layer{layer:03d}-weights.npz'
    kernels, unit = wan_weights(raw[weight_path], spec["outputs"])
    known = {(r["call"], r["temporal_pair"], r["position"]): r
             for r in input_records()["cases"] if r["layer"] == layer}
    menu = sorted(set.intersection(*(set(r["quality"]["shared/0"]) for r in known.values())))
    assert "" in menu
    cases = []
    geometry = {}
    verified = 0
    for target, call in spec["pairs"]:
        if target != layer:
            continue
        meta = report["calls"][call]
        depth = meta["cache_shape"][2]
        assert meta["input_shape"][2] == 4 and depth in (1, 2)
        assert meta["kernel"] == [3, 3, 3] and meta["stride"] == [1, 1, 1]
        assert sha256(raw[spec["capture"] + "/" + meta["arrays"]]).hexdigest() == meta["arrays_sha256"]
        geometry[str(call)] = dict(layer=meta["layer"], depth=depth, digest=meta["arrays_sha256"])
        for pair, pos, source in wan_sources(raw[spec["capture"] + "/" + meta["arrays"]], list(range(8))):
            rows = packets(source, kernels, {}, ())
            left = receive(rows[0], (), unit)
            floor = 1 << (spec["amplitude_floor_power"] - unit)
            quality = {mask: exact_metrics(rows, mask, unit, floor, left) for mask in menu}
            old = known.get((call, pair, pos))
            if old:
                for mask, observations in quality.items():
                    for reader, values in observations.items():
                        expected = old["quality"]["shared/0"][mask]["metrics"][reader]
                        assert all(expected[k] == value for k, value in values.items())
                verified += 1
            cases.append(dict(layer=layer, call=call, temporal_pair=pair, position=pos,
                              cache_depth=depth, training=old is not None, quality=quality))
    assert verified == len(known) == 8
    assert len(cases) == 32
    return dict(cases=cases, menu=menu, geometry=geometry, verified=verified,
                checkpoint=report["checkpoint"], weight_source=weight_report.get("source_sha256"),
                protocol_sha256=sha256(PROTOCOL.read_bytes()).hexdigest(),
                archive_sha256=sha256(PARENT.read_bytes()).hexdigest())


def passes(case, mask, reader, tolerance):
    selected = ("local", "sum", "difference") if reader == "all" else (reader,)
    return all(case["quality"][mask][r]["truth"] * tolerance <= case["quality"][mask][r]["amplitude"]
               for r in selected)


def prices(menu):
    order = view_order()
    baseline = issue_immediately(range(1, len(order) + 1), [2] * len(order))
    free = measure(order, baseline, menu)
    anchor = baseline[len(order) // 2 - 1] + 2 + 8 + 4
    profiles = {"static": free}
    for name, gate in (("early_hint", CONTROL_TICKS), ("late_hint", anchor + CONTROL_TICKS)):
        events = [(0, gate, CONTROL_BYTES)]
        profiles[name] = {mask: schedule(order, mask_indices(mask), gate, baseline, 0, events, CAPACITY)
                          for mask in free if not mask or baseline[mask_indices(mask)[0]] >= gate}
    return profiles


def key(case, specialize):
    prefix = (case["temporal_pair"],)
    return prefix + (case["cache_depth"],) if specialize else prefix


def fitted(train, test, menu, reader, tolerance, specialize):
    table = defaultdict(list)
    for case in train:
        table[key(case, specialize)].append(case)
    selected = {i: decision(menu, lambda mask: all(passes(r, mask, reader, tolerance) for r in cohort))
                for i, cohort in table.items()}
    prediction = []
    for case in test:
        row = selected.get(key(case, specialize), dict(mask="", **menu[""]))
        legal = passes(case, row["mask"], reader, tolerance)
        prediction.append(dict(position=case["position"], call=case["call"], layer=case["layer"],
                               temporal_pair=case["temporal_pair"], cache_depth=case["cache_depth"],
                               **row, valid=legal))
    return dict(table={",".join(map(str, k)): v["mask"] for k, v in selected.items()},
                prediction=prediction, violations=sum(not row["valid"] for row in prediction),
                raw=sum(not row["mask"] for row in prediction),
                ticks=sum(row["finish"] for row in prediction))


def reference(test, menu, reader, tolerance):
    sites = defaultdict(list)
    for case in test:
        sites[case["layer"], case["temporal_pair"], case["position"]].append(case)
    grouped = 0
    reserve = 0
    oracle = 0
    splits = []
    for site, pair in sites.items():
        fixed = decision(menu, lambda mask: all(passes(c, mask, reader, tolerance) for c in pair))
        grouped += fixed["finish"] * len(pair)
        picks = [decision(menu, lambda m: passes(c, m, reader, tolerance)) for c in pair]
        oracle += sum(r["finish"] for r in picks)
        reserve += max(r["finish"] for r in picks) * len(pair)
        if fixed["finish"] > max(r["finish"] for r in picks):
            splits.append(dict(site=site, fixed=fixed["finish"], individual=[r["finish"] for r in picks],
                               depths=[c["cache_depth"] for c in pair]))
    return dict(site_fixed=grouped, oracle=oracle, max_individual=reserve, split=splits)


def compare(paths):
    inputs = [json.loads(p.read_bytes()) for p in paths]
    assert len(inputs) == len(LAYERS) and {d["cases"][0]["layer"] for d in inputs} == set(LAYERS)
    menu = sorted(set.intersection(*(set(d["menu"]) for d in inputs)))
    calendars = prices(menu)
    results = []
    all_cases = [case for result in inputs for case in result["cases"]]
    for layer in LAYERS:
        test = [r for r in all_cases if r["layer"] == layer and not r["training"]]
        for reader, tol in CONTRACTS:
            within = [r for r in all_cases if r["layer"] == layer and r["training"]]
            transferred = [r for r in all_cases if r["layer"] != layer and r["training"]]
            baseline = reference(test, calendars["static"], reader, tol)
            oracle_with_latch = reference(test, calendars["early_hint"], reader, tol)["oracle"]
            policies = {
                name: fitted(training, test, calendars[profile], reader, tol, specialize=profile != "static")
                for name, training, profile in (
                    ("within_blind", within, "static"), ("within_hint", within, "early_hint"),
                    ("within_late", within, "late_hint"),
                    ("held_layer_blind", transferred, "static"), ("held_layer_hint", transferred, "early_hint"))
            }
            results.append(dict(layer=layer, reader=reader, tolerance=tol, count=len(test), baseline=baseline,
                                oracle_with_latch=oracle_with_latch, policies=policies))
    return dict(inputs=[sha256(p.read_bytes()).hexdigest() for p in paths], cases=results,
                geometry={k: v for d in inputs for k, v in d["geometry"].items()},
                control_bytes=CONTROL_BYTES, control_ticks=CONTROL_TICKS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, choices=LAYERS)
    parser.add_argument("--compare", type=Path, nargs=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.layer is None) == (args.compare is None):
        parser.error("provide either --layer or --compare")
    result = pack_quality(args.layer) if args.layer is not None else compare(args.compare)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
