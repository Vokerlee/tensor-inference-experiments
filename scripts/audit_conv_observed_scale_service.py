"""Verify lower observed scales and enumerate priced service with scalar graphs."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_conv_release_overhead_budgets import EMPTY, graph_tile
from bf16_common_lattice import grouped
from conv_budgeted_issues import blocks, weights


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-observed-error-scale-20261216/protocol.json"
FLOOR = 1 << 151


def checked(spec, name):
    path = ROOT / spec[name]
    assert sha256(path.read_bytes()).hexdigest() == spec[name+"_sha256"]
    return path


def archive_json(path, filename):
    with zipfile.ZipFile(path) as archive:
        return json.loads(gzip.decompress(archive.read(filename)))


def read_data(spec):
    pooled_proto = json.loads(checked(spec, "pooled_protocol").read_bytes())
    pooled = archive_json(checked(spec, "pooled_evidence"), "summary.json.gz")
    assert pooled["protocol_sha256"] == spec["pooled_protocol_sha256"]
    spatial = json.loads(checked(pooled_proto, "numeric_protocol").read_bytes())
    box = json.loads(checked(spatial, "box_protocol").read_bytes())
    joint = json.loads(checked(box, "joint_protocol").read_bytes())
    original = archive_json(checked(joint, "parent"), "cases.json.gz")
    assert original["protocol_sha256"] == spec["raw_protocol_sha256"] == joint["source_sha256"]
    numeric = json.loads(checked(spec, "raw_protocol").read_bytes())
    raw = {key: [(a//65536, b//65536) for a,b in pairs]
           for capture in numeric["archives"] for key, pairs in grouped(capture, numeric)}
    refs = {(tuple(row["key"]), row["family"]): row for row in original["cases"]
            if row["path"] == "im2col" and row["bits"] == 8}
    return pooled_proto, pooled, numeric, raw, refs


def certify(probe, capture, original, numeric, lanes, checkpoints):
    family = original["family"]
    kernels = weights(numeric["channels_per_band"], numeric["active_outputs"], family)
    hull = []
    for row, filters, _ in blocks(capture, kernels, numeric["active_outputs"], "im2col"):
        vector_bounds = []
        groups = [row[i:i+lanes] for i in range(0, len(row), lanes)]
        for kernel in filters:
            lo = hi = 0
            for i, block in enumerate(groups):
                positive = sum(x for x in block if x > 0)
                negative = -sum(x for x in block if x < 0)
                slab = kernel[lanes*i:lanes*(i+1)]
                low, high = min(slab), max(slab)
                lo += 2*(low*positive-high*negative)
                hi += 2*(high*positive-low*negative)
            vector_bounds.append([lo, hi])
        hull.append(vector_bounds)
    outputs = numeric["active_outputs"]

    def intervals_at(site, taken):
        intervals = [[0, 0] for _ in range(outputs)]
        for tap in range(9):
            index = 9*site+tap
            for out in range(outputs):
                stored = original["records"][index]["reference"][4*out+site]
                left, right = hull[index][out]
                assert left <= stored <= right
                lo, hi = (stored, stored) if tap in taken else (left, right)
                intervals[out][0] += lo
                intervals[out][1] += hi
        return intervals

    initial = [intervals_at(site, set()) for site in range(4)]
    site = min(range(4), key=lambda s: (-max(abs(x) for pair in initial[s] for x in pair), s))
    order = sorted(range(9), key=lambda t: (-max(r-l for l, r in hull[9*site+t]), t))
    assert (probe["site"], probe["order"]) == (site, order)
    assert set(probe["scale"]) == {str(n) for n in checkpoints}
    verified = {}
    for count in checkpoints:
        bounds = [intervals_at(j, set(order[:count]) if j == site else set()) for j in range(4)]
        for j, items in enumerate(bounds):
            for out, (low, high) in enumerate(items):
                assert low <= original["reference"][4*out+j] <= high
        verified[count] = max(FLOOR, max(max(lo, -hi, 0) for row in bounds for lo, hi in row))
        assert verified[count] == probe["scale"][str(count)] <= original["amplitude"]
    return verified


def numeric_service(combo, menus, limits, rate, count, stats):
    state = EMPTY
    capacity, inputs = limits
    for i, index in enumerate(combo):
        mode, cuts, jobs, targets = menus[i][index]["plan"]
        raw = max(state[0], state[7][-inputs] if len(state[7]) >= inputs else 0)+16
        observe_done = raw+stats
        matrix = state[4]
        if count:
            observe_done = max(observe_done, matrix)+2*rate[3]*count
            matrix = observe_done
        shadow = (max(state[0], observe_done-16), *state[1:4], matrix, *state[5:])
        candidate = dict(duration=cuts, jobs=[[cut] for cut in jobs], targets=targets)
        result = graph_tile(shadow, mode, candidate, True, capacity, inputs, rate, 0, 0)
        assert result[0] == max(raw, observe_done)
        state = (raw, *result[1:])
    return state[6]


def optimize(menus, scale, amplitude, limits, rate, count, stats, denominator, cache):
    normalized = [[Fraction(*item["bound"])*a/lower for item in menu]
                  for menu, a, lower in zip(menus, amplitude, scale, strict=True)]
    selected = [[i for i, value in enumerate(row) if value <= Fraction(1,32)] for row in normalized]
    end = None
    leaves = 0
    for choice in product(*selected):
        if sum(normalized[i][j] for i, j in enumerate(choice)) > Fraction(len(menus), denominator):
            continue
        key = choice, count, stats
        if key not in cache:
            cache[key] = numeric_service(choice, menus, limits, rate, count, stats)
        finish = cache[key]
        leaves += 1
        end = finish if end is None else min(end, finish)
    return end, leaves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory/"summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    parent, content, numeric, raw, refs = read_data(spec)
    counts, totals, witnesses, recoveries = Counter(), defaultdict(Counter), {}, Counter()
    for cohort, prior in zip(report["cohorts"], content["cohorts"], strict=True):
        assert cohort["keys"] == prior["keys"] and cohort["family"] == prior["family"]
        keys = [tuple(row) for row in cohort["keys"]]
        originals = [refs[key, cohort["family"]] for key in keys]
        amplitudes = [record["amplitude"] for record in originals]
        assert cohort["amplitudes"] == amplitudes
        certified = [certify(probe, raw[key], orig, numeric, spec["range_lanes"], spec["probes"])
                     for probe, key, orig in zip(cohort["observed"], keys, originals, strict=True)]
        scales = {"oracle": amplitudes, "floor": [FLOOR]*len(keys)}
        scales.update({f"tap/{n}": [row[n] for row in certified] for n in spec["probes"]})
        for method, observed in scales.items():
            recoveries[method] += sum(2*low >= high for low, high in zip(observed, amplitudes, strict=True))
        limits = parent["result_budget_bytes"], parent["input_slots"]
        prior_settings = [case for case in prior["settings"] if case["layout"] == spec["layout"]]
        for setting, old in zip(cohort["settings"], prior_settings, strict=True):
            assert setting["rate"] == old["rate"]
            optimum = min(row["last"] for row in old["result"]["by_readout"][0]["pooled"].values())
            floor = setting["result"]["floor"]["free"]["last"]
            assert set(setting["result"]) == set(scales)
            cache = {}
            for method, values in scales.items():
                timings = setting["result"][method]
                for label in ("free", "paid"):
                    probe = label == "paid" and method.startswith("tap/")
                    count = int(method.split("/")[1]) if probe else 0
                    stats = spec["stats_slots"] if probe else 0
                    result = timings[label]
                    finish, leaves = optimize(prior["menu"], values, amplitudes, limits,
                                              setting["rate"], count, stats, parent["common_budget_denominator"], cache)
                    choice = result["selection"]
                    normalized = [Fraction(*menu[j]["bound"])*a/lower
                                  for menu,j,a,lower in zip(prior["menu"], choice, amplitudes, values, strict=True)]
                    assert max(normalized) <= Fraction(1,32) and sum(normalized) <= Fraction(len(keys),64)
                    assert finish == result["last"] and leaves == result["leaves"]
                    assert numeric_service(choice, prior["menu"], limits, setting["rate"], count, stats) == finish
                    stats = totals[method+"/"+label]
                    stats["cases"] += 1
                    stats["beats_floor"] += finish < floor
                    stats["matches_oracle"] += finish == optimum
                    gain = floor - finish
                    if gain > witnesses.get(method+"/"+label, {"gain":0})["gain"]:
                        witnesses[method+"/"+label] = dict(gain=gain, floor=floor, last=finish, oracle=optimum,
                                                           keys=keys, family=cohort["family"], rate=setting["rate"])
                assert timings["paid"]["last"] >= timings["free"]["last"] >= optimum
            assert setting["result"]["oracle"]["free"]["last"] == optimum
            counts["service_cases"] += 1
            counts["timing_replays"] += len(cache)
        counts["tiles"] += len(keys)
    result = dict(counts=dict(counts), totals={key: dict(value) for key,value in totals.items()},
                  witnesses=witnesses, half_scale_coverage=dict(recoveries), cohorts=len(content["cohorts"]))
    (args.directory/"audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
