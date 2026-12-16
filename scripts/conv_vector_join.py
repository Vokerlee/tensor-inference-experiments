"""Compose signed convolution error intervals through a residual vector readout."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked, read_data
from conv_budgeted_issues import blocks, weights
from conv_cohort_service import EMPTY
from conv_observed_error_scale import FLOOR, intervals
from conv_result_release_granularity import step


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-vector-join-20261216/protocol.json"
METHODS = ("scalar", "coordinate", "receiver", "oracle")


def relu_range(x, error):
    """Extrema of ReLU(x+error)-ReLU(x) on two independent intervals."""
    left, right = x
    lo, hi = error
    lower_x = right if lo < 0 else left
    upper_x = left if hi < 0 else right
    return (max(0, lower_x+lo)-max(0, lower_x),
            max(0, upper_x+hi)-max(0, upper_x))


def reference_box(capture, spec, family, lanes):
    out = spec["active_outputs"]
    kernels = weights(spec["channels_per_band"], out, family)
    ordered = [intervals(row, coeffs, lanes)
               for row, coeffs, _ in blocks(capture, kernels, out, "im2col")]
    return [(sum(ordered[t][o][0] for t in range(site*9, (site+1)*9)),
             sum(ordered[t][o][1] for t in range(site*9, (site+1)*9)))
            for o in range(out) for site in range(4)]


def sources(spec):
    parent, content, numeric, raw, originals = read_data(spec)
    spatial = json.loads((ROOT / parent["numeric_protocol"]).read_bytes())
    enclosing = json.loads((ROOT / spatial["box_protocol"]).read_bytes())
    joint = json.loads((ROOT / enclosing["joint_protocol"]).read_bytes())
    archive = archive_json(checked(joint, "parent"), "cases.json.gz")
    paths = {(tuple(item["key"]), item["family"], item["path"]): item
             for item in archive["cases"] if item["bits"] == 8}
    return parent, content, numeric, raw, originals, paths


def action_envelopes(actions, exact, box, paths):
    result = []
    for action in actions:
        trace = paths[action["path"]]
        assert trace["reference"] == exact["reference"]
        radius = int(Fraction(*action["bound"])*exact["amplitude"])
        selected = [trace["records"][i] for i in trace["order"][:action["prefix"]]]
        envelope, realized = [], []
        for j, (reference, hull) in enumerate(zip(exact["reference"], box, strict=True)):
            pre = tuple(sum(item[key][j] for item in selected) for key in ("lower", "upper"))
            error = sum(item["error"][j] for item in selected)
            lo, hi = relu_range(hull, pre)
            actual = max(0, reference+error)-max(0, reference)
            lower, upper = max(lo,-radius), min(hi,radius)
            assert lower <= actual <= upper
            envelope.append((lower,upper))
            realized.append(actual)
        result.append((radius,envelope,realized))
    return result


def signed(box, sign):
    return box if sign == 1 else (-box[1],-box[0])


def readout_reference(boxes, exact, signs):
    reference, result = [], []
    for hulls, values in zip(zip(*boxes, strict=True), zip(*exact, strict=True), strict=True):
        oriented = [signed((max(lo,0),max(hi,0)), sign)
                    for (lo,hi), sign in zip(hulls, signs, strict=True)]
        result.append(tuple(map(sum, zip(*oriented, strict=True))))
        reference.append(sum(max(0,x)*s for x,s in zip(values, signs, strict=True)))
    return result, reference


def bounds(chosen, signs, boxes, exact):
    scalar = sum(row[0] for row in chosen)
    coordinate = receiver = oracle = 0
    for j, (pre, origin) in enumerate(zip(boxes, exact, strict=True)):
        terms = [signed(row[1][j], sign) for row,sign in zip(chosen, signs, strict=True)]
        lo, hi = map(sum,zip(*terms, strict=True))
        err = sum(row[2][j]*sign for row,sign in zip(chosen, signs, strict=True))
        lower, upper = relu_range(pre, (lo,hi))
        observed = max(0,origin+err)-max(0,origin)
        assert lower <= observed <= upper
        coordinate = max(coordinate, -lo, hi)
        receiver = max(receiver, -lower, upper)
        oracle = max(oracle, abs(observed))
    assert scalar >= coordinate >= receiver >= oracle
    return scalar,coordinate,receiver,oracle


def timings(menu, choices, limits, rate):
    state = EMPTY
    for actions,j in zip(menu,choices,strict=True):
        state,_ = step(state,actions[j]["plan"],limits,rate)
    return state[6]


def solve(menus, observations, refs, readouts, rates, limits, denominator):
    results = [{name:{label:{method:None for method in METHODS} for label in ("coarse","exact")}
                for name in readouts} for _ in rates]
    counts = {name:{label:dict.fromkeys(METHODS,0) for label in ("coarse","exact")} for name in readouts}
    for choice in product(*(range(len(row)) for row in menus)):
        chosen = [actions[j] for actions,j in zip(observations,choice,strict=True)]
        passes = []
        for name, signs in readouts.items():
            box, exact, scales = refs[name]
            upper = bounds(chosen, signs, box, exact)
            for label,scale in scales.items():
                for method,value in zip(METHODS,upper,strict=True):
                    if value*denominator <= scale:
                        counts[name][label][method] += 1
                        passes.append((name,label,method))
        if passes:
            for rate, table in zip(rates,results,strict=True):
                end = timings(menus,choice,limits,rate)
                for name,label,method in passes:
                    row = table[name][label]
                    if row[method] is None or end < row[method]["last"]:
                        row[method] = dict(last=end,selection=choice)
    return results, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    parent, content, numeric, raw, originals, paths = sources(spec)
    limits = parent["input_slots"],parent["result_budget_bytes"],spec["layout"]
    cases = []
    for group in content["cohorts"]:
        keys = [tuple(key) for key in group["keys"]]
        family = group["family"]
        boxes = [reference_box(raw[key],numeric,family,spec["range_lanes"]) for key in keys]
        exact = [originals[key,family] for key in keys]
        obs = [action_envelopes(menu,orig,box,{path:paths[key,family,path] for path in ("im2col","winograd")})
               for key,menu,orig,box in zip(keys,group["menu"],exact,boxes,strict=True)]
        refs = {}
        for name,signs in spec["readouts"].items():
            box, value = readout_reference(boxes,[item["reference"] for item in exact],signs)
            assert all(lo <= x <= hi for (lo,hi),x in zip(box,value,strict=True))
            scales = dict(coarse=max(4*FLOOR,max(lo for lo,_ in box)),exact=max(4*FLOOR,max(value)))
            assert scales["coarse"] <= scales["exact"]
            refs[name] = box,value,scales
        rates = [row["rate"] for row in group["settings"] if row["layout"] == spec["layout"]]
        result, counts = solve(group["menu"],obs,refs,spec["readouts"],rates,limits,spec["denominator"])
        cases.append(dict(keys=keys,family=family,rates=rates,result=result,counts=counts,
                          scales={name: row[2] for name,row in refs.items()}))
    args.output.mkdir(parents=True,exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),cohorts=cases)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report,separators=(",",":")).encode()+b"\n",mtime=0))
    print("Computed nested vector-receiver admissions for",len(cases),"cohorts",flush=True)


if __name__ == "__main__":
    main()
