"""Optimize certified convolution precision and path choices under shared readout budgets."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from math import lcm
from pathlib import Path
import zipfile

from conv_cohort_service import EMPTY, cohorts, prepared_plan
from conv_format_lifetimes import frozen, lifetime, records, requests
from conv_result_release_granularity import step
from conv_timed_format_service import direct_plan, winograd_plan


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-pooled-error-service-20261216/protocol.json"
PATHS = ("im2col", "winograd")
BUDGETS = ("local", "prefix", "pooled")


def keyed(path):
    return tuple(path["key"]), path["family"], path["path"], path["bits"]


def member(blob, name):
    with zipfile.ZipFile(BytesIO(blob)) as archive:
        return json.loads(gzip.decompress(archive.read(name)))


def load(spec):
    numeric = json.loads(frozen(spec, "numeric_protocol"))
    spatial = records(frozen(spec, "spatial_evidence"))
    assert spatial["protocol_sha256"] == spec["numeric_protocol_sha256"]
    box = json.loads(frozen(numeric, "box_protocol"))
    continuous = member(frozen(numeric, "box_evidence"), "certificates.json.gz")
    assert continuous["protocol_sha256"] == numeric["box_protocol_sha256"]
    joint = json.loads(frozen(box, "joint_protocol"))
    prepared = records(frozen(box, "joint_evidence"))
    assert prepared["protocol_sha256"] == box["joint_protocol_sha256"]
    raw = (ROOT / joint["parent"]).read_bytes()
    assert sha256(raw).hexdigest() == joint["parent_sha256"]
    origin = member(raw, "cases.json.gz")
    assert origin["protocol_sha256"] == joint["source_sha256"]
    assert numeric["direction_denominator"] == joint["direction_denominator"]
    parent = json.loads(frozen(spec, "cohort_protocol"))
    frozen(parent, "tile_protocol")
    grid = records(frozen(parent, "tile_evidence"))
    assert grid["protocol_sha256"] == parent["tile_protocol_sha256"]
    keys = [keyed(case) for case in origin["cases"]]
    return ({keyed(case): case for case in origin["cases"]},
            {keyed(case): case for case in prepared["cases"]},
            {keyed(case): case for case in spatial["cases"]},
            dict(zip(keys, continuous["certificates"], strict=True)),
            numeric["direction_denominator"], parent, grid["cases"])


@dataclass(frozen=True)
class Action:
    path: str
    count: int
    bound: Fraction
    realized: Fraction
    duration: tuple


def make_plan(path, order, count, capacity):
    if path == "winograd":
        return winograd_plan(order, count)
    selected = set(order[:count])
    masks = [sum(1 << tap for tap in range(9) if 9*site+tap in selected) for site in range(4)]
    facts = lifetime(requests("site-major", masks, None), "first-use", 512, 258)
    if max(facts["baseline"]) > capacity:
        return None
    return direct_plan(masks, None, capacity)


def actions(tile, data, spec):
    origin, prepared, spatial, continuous, denom, _, _ = data
    result = []
    left, right = (origin[tuple(tile["key"]), tile["family"], path, 8] for path in PATHS)
    assert (left["amplitude"], left["reference"]) == (right["amplitude"], right["reference"])
    for path in PATHS:
        key = tuple(tile["key"]), tile["family"], path, 8
        trace = origin[key]
        amplitude = trace["amplitude"]
        view = next(item for item in prepared[key]["views"] if item["group"] == 32)
        bounds = {row["prefix"]: Fraction(row["bounds"][2], denom*amplitude)
                  for row in view["stats"] if row["receiver"] == "relu"}
        exact = {row["prefix"]: Fraction(row["bounds"][3], denom*amplitude)
                 for row in view["stats"] if row["receiver"] == "relu"}
        for receiver, prefix, bound in spatial[key]["bounds"]:
            if receiver == "relu":
                bounds[prefix] = min(bounds[prefix], Fraction(bound, denom*amplitude))
        for row in continuous[key]:
            if row["receiver"] == "relu" and "bound" in row:
                prefix = row["prefix"]
                bounds[prefix] = min(bounds[prefix], Fraction(*row["bound"])/amplitude)
        assert all(bounds[k] >= exact[k] >= 0 for k in bounds)
        feasible = {}
        for count, bound in bounds.items():
            if bound <= Fraction(1, 32):
                plan = make_plan(path, trace["order"], count, spec["input_budget_bytes"])
                if plan is not None:
                    feasible[count] = prepared_plan(dict(plans={path: plan}), path)
        counts = {0} | {max(k for k in feasible if bounds[k]*budget <= 1)
                        for budget in spec["prefix_budget_denominators"] if budget}
        for count in sorted(counts):
            result.append(Action(path, count, bounds[count], exact[count], feasible[count]))
    return result


def search(candidates, limits, rate, spec):
    weights = spec["readout_weights"]
    scale = lcm(spec["common_budget_denominator"], *(a.bound.denominator for row in candidates for a in row))
    quota = scale // spec["common_budget_denominator"]
    costs = [[int(a.bound*scale) for a in row] for row in candidates]
    target = [sum(row)*quota for row in weights]
    advances = [[row[:i+1] for i in range(len(row))] for row in weights]
    prefixes = [[sum(item)*quota for item in row] for row in advances]
    best = [[{} for _ in BUDGETS] for _ in weights]
    count = 0

    def visit(i, state, sequence, sums, local, prefix, last):
        nonlocal count
        if i == len(candidates):
            count += 1
            modes = {candidates[site][index].path for site, index in enumerate(sequence)}
            family = "mixed" if len(modes) > 1 else next(iter(modes))
            for w, collection in enumerate(best):
                for admitted, policy in zip((local, prefix[w], sums[w] <= target[w]), collection, strict=True):
                    if admitted and (family not in policy or last < policy[family]["last"]):
                        policy[family] = dict(last=last, selection=sequence)
            return
        for index, action in enumerate(candidates[i]):
            metric = costs[i][index]
            more = [current+row[i]*metric for current, row in zip(sums, weights, strict=True)]
            if not any(total <= cap for total, cap in zip(more, target, strict=True)):
                continue
            next_state, (_, finish) = step(state, action.duration, limits, rate)
            visit(i+1, next_state, (*sequence, index), more, local and metric <= quota,
                  [valid and more[w] <= prefixes[w][i] for w, valid in enumerate(prefix)], finish)

    visit(0, EMPTY, (), [0]*len(weights), True, [True]*len(weights), 0)
    return dict(checked=count, by_readout=[dict(zip(BUDGETS, record, strict=True)) for record in best])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    data = load(spec)
    _, _, _, _, _, parent, tiles = data
    report = []
    for group in cohorts(tiles, parent["cohort_size"]):
        group_actions = [actions(tile, data, spec) for tile in group]
        settings = []
        for rate, layout in product(parent["rates"], spec["layouts"]):
            limits = spec["input_slots"], spec["result_budget_bytes"], layout
            settings.append(dict(rate=rate, layout=layout, result=search(group_actions, limits, rate, spec)))
        menu = [[dict(path=a.path, prefix=a.count, bound=list(a.bound.as_integer_ratio()),
                      realized=list(a.realized.as_integer_ratio()), plan=a.duration) for a in row] for row in group_actions]
        report.append(dict(keys=[row["key"] for row in group], family=group[0]["family"], menu=menu,
                           settings=settings))
    args.output.mkdir(exist_ok=False, parents=True)
    result = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=report)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(result, separators=(",", ":")).encode()+b"\n", mtime=0))
    print("Computed error-allocation service optima for", len(report), "cohorts", flush=True)


if __name__ == "__main__":
    main()
