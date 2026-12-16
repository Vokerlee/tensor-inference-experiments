"""Audit signed interval composition and modeled vector-receiver admissions."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations_with_replacement, product
import json
from pathlib import Path

from audit_conv_observed_scale_service import numeric_service
from conv_budgeted_issues import blocks, weights
from conv_vector_join import PROTOCOL, relu_range, sources


def relu(value):
    return value if value > 0 else 0


def images(center, difference):
    corners = [relu(a+b)-relu(a) for a,b in product(center,difference)]
    return min(corners),max(corners)


def audit_envelope():
    intervals = tuple(combinations_with_replacement(range(-4,5),2))
    for (a,b),(c,d) in product(intervals,repeat=2):
        actual = [relu(x+e)-relu(x) for x in range(a,b+1) for e in range(c,d+1)]
        assert relu_range((a,b),(c,d)) == images((a,b),(c,d)) == (min(actual),max(actual))
    return len(intervals)**2


def raw_reference(raw, family, source, lanes):
    out = source["active_outputs"]
    filters = weights(source["channels_per_band"],out,family)
    hull = [[0,0] for _ in range(4*out)]
    for values, coefficients, mask in blocks(raw,filters,out,"im2col"):
        site = mask.index(1)
        for o, coeff in enumerate(coefficients):
            lower,upper = hull[4*o+site]
            for i in range(0,len(values),lanes):
                spread = coeff[i:i+lanes]
                for x in values[i:i+lanes]:
                    left = 2*min(spread)*x
                    right = 2*max(spread)*x
                    lower += min(left,right)
                    upper += max(left,right)
            hull[4*o+site] = [lower,upper]
    return hull


def states(menu, original, refs):
    results = []
    for option in menu:
        trace = refs[option["path"]]
        assert trace["reference"] == original
        admitted = set(trace["order"][:option["prefix"]])
        magnitude = int(Fraction(*option["bound"])*trace["amplitude"])
        action = []
        for j,position in enumerate(original):
            terms = [v for k,v in enumerate(trace["records"]) if k in admitted]
            w1,w2,actual = (sum(row[field][j] for row in terms) for field in ("lower","upper","error"))
            action.append((w1,w2,relu(position+actual)-relu(position)))
        results.append((magnitude,action))
    return results


def with_box(actions, hull):
    rows = []
    for radius,action in actions:
        vectors = []
        for box,(low,high,actual) in zip(hull,action,strict=True):
            lo,hi = images(box,(low,high))
            clipped = max(lo,-radius),min(hi,radius)
            assert clipped[0] <= actual <= clipped[1]
            vectors.append((*clipped,actual))
        rows.append((radius,vectors))
    return rows


def join_reference(bases, hulls, coeffs):
    points, intervals = [], []
    for coords, refs in zip(zip(*bases,strict=True),zip(*hulls,strict=True),strict=True):
        base = lo = hi = 0
        for z,(a,b),c in zip(coords,refs,coeffs,strict=True):
            base += c*relu(z)
            u,v = c*relu(a),c*relu(b)
            lo += min(u,v)
            hi += max(u,v)
        assert lo <= base <= hi
        points.append(base)
        intervals.append((lo,hi))
    return points,intervals


def error_of(options, coeffs, points, intervals):
    radius = sum(row[0]*abs(sign) for row,sign in zip(options,coeffs,strict=True))
    signed = end = actual = 0
    for p,r,xs in zip(points,intervals,zip(*(row[1] for row in options),strict=True),strict=True):
        lo = hi = delta = 0
        for c,(a,b,e) in zip(coeffs,xs,strict=True):
            lo += min(c*a,c*b)
            hi += max(c*a,c*b)
            delta += c*e
        e0,e1 = images(r,(lo,hi))
        err = relu(p+delta)-relu(p)
        assert e0 <= err <= e1
        signed = max(signed,abs(lo),abs(hi))
        end = max(end,abs(e0),abs(e1))
        actual = max(actual,abs(err))
    assert radius >= signed >= end >= actual
    return dict(scalar=radius,coordinate=signed,receiver=end,oracle=actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory/"summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    parent, content, numeric, raw, originals, paths = sources(spec)
    limits = parent["result_budget_bytes"],parent["input_slots"]
    counters = Counter(rectangles=audit_envelope())
    totals = {}
    witnesses = {}
    for cohort,prior in zip(report["cohorts"],content["cohorts"],strict=True):
        assert cohort["keys"] == prior["keys"] and cohort["family"] == prior["family"]
        keys = [tuple(key) for key in prior["keys"]]
        family = prior["family"]
        menu = prior["menu"]
        bases = [originals[key,family]["reference"] for key in keys]
        hulls = [raw_reference(raw[key],family,numeric,spec["range_lanes"]) for key in keys]
        rects = [with_box(states(choices,base,{p:paths[key,family,p] for p in ("im2col","winograd")}),hull)
                 for choices,base,key,hull in zip(menu,bases,keys,hulls,strict=True)]
        rates = [row["rate"] for row in prior["settings"] if row["layout"] == spec["layout"]]
        assert cohort["rates"] == rates
        cache = {}
        for name, coeffs in spec["readouts"].items():
            points,intervals = join_reference(bases,hulls,coeffs)
            floor = 1 << 153
            quotas = {"coarse":max(floor,max(lo for lo,_ in intervals)),
                      "exact":max(floor,max(points))}
            assert cohort["scales"][name] == quotas
            minima = [{policy:{} for policy in quotas} for _ in rates]
            admissible = {policy:Counter() for policy in quotas}
            seen = set()
            for sequence in product(*(range(len(row)) for row in menu)):
                rows = [steps[index] for steps,index in zip(rects,sequence,strict=True)]
                costs = error_of(rows,coeffs,points,intervals)
                selected = [(policy,method) for policy,scale in quotas.items()
                            for method,value in costs.items() if value*spec["denominator"] <= scale]
                for policy,method in selected:
                    admissible[policy][method] += 1
                if selected:
                    if sequence not in cache:
                        cache[sequence] = [numeric_service(sequence,menu,limits,rate,0,0) for rate in rates]
                    for table,record,finish in zip(minima,cohort["result"],cache[sequence],strict=True):
                        for policy,method in selected:
                            best = table[policy].get(method)
                            table[policy][method] = finish if best is None else min(best,finish)
                            target = record[name][policy][method]
                            if list(sequence) == target["selection"]:
                                assert finish == target["last"]
                                seen.add((policy,method,tuple(sequence)))
                counters["join_replays"] += 1
            assert cohort["counts"][name] == admissible
            for record,optimum,rate in zip(cohort["result"],minima,rates,strict=True):
                for policy,methods in optimum.items():
                    assert {k:v["last"] for k,v in record[name][policy].items()} == methods
                    for method in methods:
                        selection = tuple(record[name][policy][method]["selection"])
                        assert (policy,method,selection) in seen
                    group = totals.setdefault(name+"/"+policy,Counter())
                    group["cases"] += 1
                    for better,worse in (("coordinate","scalar"),("receiver","coordinate"),("receiver","scalar")):
                        delta = methods[worse]-methods[better]
                        assert delta >= 0
                        measure = better+"_over_"+worse
                        group[measure] += delta > 0
                        label = name+"/"+policy+"/"+measure
                        if delta > witnesses.get(label,{"headroom":0})["headroom"]:
                            witnesses[label] = dict(headroom=delta,slots=methods,rate=rate,
                                keys=keys,family=family,
                                paths={m:[menu[i][j]["path"] for i,j in enumerate(v["selection"])]
                                       for m,v in record[name][policy].items()})
                    group["receiver_matches_oracle"] += methods["receiver"] == methods["oracle"]
        counters["timing_replays"] += len(cache)*len(rates)
        counters["cohorts"] += 1
    summary = dict(counts=dict(counters),totals=totals,witnesses=witnesses)
    (args.directory/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
