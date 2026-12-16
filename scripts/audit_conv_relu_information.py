"""Audit branch message partitions, independent interval transfer, and priced choices."""

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
from hashlib import sha256
from itertools import combinations_with_replacement, product
import json
from pathlib import Path

from audit_conv_budgeted_issues import block_inputs
from audit_conv_observed_scale_service import numeric_service
from audit_conv_shared_join import coefficients, decompose, original_view, project
from audit_conv_vector_join import images, join_reference, relu
from conv_relu_information import PROTOCOL, fixed_messages, input_records, price_choices


MODES = ("box","sign","margin2","margin3","stable","exact","oracle")


def decode(value, original, edges):
    lo,hi = original
    cuts = [lo,*sorted({edge for edge in edges if lo < edge <= hi}),hi+1]
    index = bisect_right(cuts,value)-1
    assert 0 <= index < len(cuts)-1
    return cuts[index],cuts[index+1]-1


def messages(value, coarse, errors):
    lower = min(0,*(-item[1] for item in errors))
    upper = max(0,*(-item[0] for item in errors))
    basic = [0]
    middle = [0,lower+1] if lower+1 < 0 else [0]
    if upper > 0:
        middle.append(upper)
    left = (lower-1)//2+1
    right = (upper-1)//2+1
    full = middle + [c for c in (left,right) if lower+1 < c < 0 or 0 < c < upper]
    return [decode(value,coarse,edges) for edges in (basic,middle,full)]


def audit_messages():
    checks = 0
    intervals = tuple(combinations_with_replacement(range(-4,5),2))
    for (lo,hi), negative, positive in product(intervals,range(-5,1),range(6)):
        for value in range(lo,hi+1):
            decoded = messages(value,(lo,hi),[(-positive,-negative)])
            assert list(fixed_messages(value,(lo,hi),negative,positive)) == decoded
            checks += 1
    return checks


def intersect(a,b):
    result = max(a[0],b[0]),min(a[1],b[1])
    assert result[0] <= result[1]
    return result


def make_options(menu, capture, original, traces, family, source, spec):
    channels,outputs = source["channels_per_band"],source["active_outputs"]
    lanes = spec["range_lanes"]
    full,ranges = coefficients(channels,outputs,family,lanes)
    coarse,actions = decompose(menu,capture,original,traces,family,full,ranges,lanes)
    direct = [row for row,_,_ in block_inputs(capture,outputs,family,"im2col")]
    raw = original_view(direct)
    possible = [project(rows,ranges,lanes) for rows,_ in actions]
    causal = [project(raw,coefficients(channels,outputs,family,size)[1],size) for size in spec["source_lanes"]]
    result = []
    for case,(_,action) in zip(possible,actions,strict=True):
        record = []
        for j,(box,value,err) in enumerate(zip(coarse,original["reference"],case,strict=True)):
            state = action[j]
            opts = messages(value,box,[items[j] for items in possible])
            hints = [intersect(state["box"],images(info,err)) for info in opts]
            active = min(value,value+err[0]) >= 0
            inactive = max(value,value+err[1]) <= 0
            stable = intersect(state["box"],err if active else ((0,0) if inactive else state["box"]))
            actual = state["observed"]
            source = [intersect(state["box"],images(intersect(box,hulls[j]),err)) for hulls in causal]
            variants = (state["box"],*hints,stable,state["hint"],(actual,actual),*source)
            assert all(lo <= actual <= hi for lo,hi in variants)
            record.append(variants)
        result.append(tuple(record))
    return coarse,result


def pair_bounds(a,b,sa,sb):
    merged = []
    for left,right in zip(a,b,strict=True):
        row = []
        for x,y in zip(left,right,strict=True):
            f,g = sa*x[0],sa*x[1]
            h,k = sb*y[0],sb*y[1]
            row.append((min(f,g)+min(h,k),max(f,g)+max(h,k)))
        merged.append(tuple(row))
    return tuple(merged)


def measures(a,b,ref,values):
    amounts = [0]*len(a[0])
    oracle = MODES.index("oracle")
    for x,y,hull,z in zip(a,b,ref,values,strict=True):
        exact = relu(z+x[oracle][0]+y[oracle][0])-relu(z)
        for i,((a0,a1),(b0,b1)) in enumerate(zip(x,y,strict=True)):
            if i != oracle:
                lo,hi = images(hull,(a0+b0,a1+b1))
                assert lo <= exact <= hi
                amounts[i] = max(amounts[i],abs(lo),abs(hi))
        amounts[oracle] = max(amounts[oracle],abs(exact))
    old,sign,m2,m3,stable,truth,exact,*causal = amounts
    assert old >= sign >= m2 >= m3 >= truth >= exact
    assert old >= stable >= truth
    assert all(old >= bound >= exact for bound in causal)
    return amounts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory/"summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    observer = (*MODES,*(f"G{g}" for g in spec["source_lanes"]))
    policies = price_choices(spec)
    labels = [f"{mode}/{slots}" for mode,slots in policies]
    totals = {}
    witness = {}
    counters = Counter(message_cells=audit_messages())
    for results,(items,old) in zip(report["cohorts"],input_records(spec),strict=True):
        parent,numeric,cohort,vector,traces,captures,exact = items
        menu = cohort["menu"]
        family = cohort["family"]
        rates = vector["rates"]
        limits = parent["result_budget_bytes"],parent["input_slots"]
        assert results["keys"] == cohort["keys"] and results["family"] == family
        refs,actions = zip(*(make_options(m,r,x,t,family,numeric,spec)
                             for m,r,x,t in zip(menu,captures,exact,traces,strict=True)),strict=True)
        cache = {}
        for name,signs in spec["readouts"].items():
            points,intervals = join_reference([x["reference"] for x in exact],refs,signs)
            goal = vector["scales"][name]["exact"]
            assert goal == max(1<<153,max(points))
            tests = [{(a,b):pair_bounds(x,y,signs[i],signs[i+1])
                      for a,x in enumerate(actions[i]) for b,y in enumerate(actions[i+1])} for i in (0,2)]
            count = dict.fromkeys(observer,0)
            minima = [dict.fromkeys(labels) for _ in rates]
            for selection in product(*(range(len(row)) for row in menu)):
                current = measures(tests[0][selection[:2]],tests[1][selection[2:]],intervals,points)
                valid = [o for o,v in zip(observer,current,strict=True) if v*spec["denominator"] <= goal]
                for o in valid:
                    count[o] += 1
                for mode,slots in policies:
                    if mode not in valid:
                        continue
                    key = selection,slots
                    if key not in cache:
                        cache[key] = [numeric_service(selection,menu,limits,rate,0,slots) for rate in rates]
                    label = f"{mode}/{slots}"
                    for records,end in zip(minima,cache[key],strict=True):
                        previous = records[label]
                        records[label] = end if previous is None else min(previous,end)
                counters["certified_sequences"] += 1
            assert results["counts"][name] == count
            for key,prior_key in (("box","box"),("exact","hint"),("oracle","oracle")):
                assert count[key] == old["counts"][name][prior_key]
            group = totals.setdefault(name,Counter())
            group.update(count)
            for i,(wanted,actual,rate) in enumerate(zip(minima,results["best"],rates,strict=True)):
                observed = actual[name]
                assert wanted == {key:value["last"] for key,value in observed.items()}
                assert wanted["box/0"] == old["best"][i][name]["box"]["last"]
                assert wanted["exact/0"] == old["best"][i][name]["hint"]["last"]
                for key,solution in observed.items():
                    mode,slots = key.split("/")
                    sequence = tuple(solution["selection"])
                    cost = measures(tests[0][sequence[:2]],tests[1][sequence[2:]],intervals,points)
                    assert cost[observer.index(mode)]*spec["denominator"] <= goal
                    assert cache[sequence,int(slots)][i] == solution["last"]
                    gain = wanted["box/0"]-wanted[key]
                    group[key+"/faster"] += gain > 0
                    group[key+"/slower"] += gain < 0
                    group[key+"/matches_exact"] += wanted[key] == wanted["exact/0"]
                    info = f"{name}/{key}"
                    if gain > witness.get(info,{"gain":0})["gain"]:
                        witness[info] = dict(gain=gain,slots=wanted,keys=cohort["keys"],family=family,rate=rate)
                group["time_settings"] += 1
        counters["timing_replays"] += len(cache)*len(rates)
        counters["cohorts"] += 1
    summary = dict(counts=dict(counters),totals=totals,witnesses=witness)
    (args.directory/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
