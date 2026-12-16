"""Independently verify spatial coefficient coupling and the timed admission frontier."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_budgeted_issues import block_inputs, filter_value, round_independently
from audit_conv_observed_scale_service import numeric_service
from audit_conv_shared_spatial_residual import WINDOWS, algebra, spatial_planes
from audit_conv_vector_join import images, join_reference, relu, states, with_box
from conv_shared_join import METHODS, PROTOCOL, cohort_inputs


def masses(row, lanes):
    ends = []
    for i in range(0,len(row),lanes):
        values = row[i:i+lanes]
        plus = sum(x for x in values if x > 0)
        minus = sum(x for x in values if x < 0)
        ends.append((plus,minus))
    return ends


def project(rows, extrema, lanes):
    moments = [masses(row,lanes) for row in rows]
    return [
        (2*sum(a*p+b*n for (a,b),(p,n) in zip(kernel,row,strict=True)),
         2*sum(b*p+a*n for (a,b),(p,n) in zip(kernel,row,strict=True)))
        for kernel in extrema for row in moments
    ]


def coefficients(channels, outputs, family, lanes):
    full = [[filter_value(c,o,r,s,family)
             for r,s in product(range(3),repeat=2) for c in range(channels)] for o in range(outputs)]
    extrema = [[(min(k[i:i+lanes]),max(k[i:i+lanes])) for i in range(0,len(k),lanes)] for k in full]
    return full,extrema


def original_view(direct):
    return [tuple(4*x for values in direct[site*9:site*9+9] for x in values) for site in range(4)]


def replay_residuals(mode, selected):
    if mode == "im2col":
        return original_view(selected)
    image = spatial_planes(selected)
    return [tuple(x for _,_,pixel in window for x in image[pixel]) for window in WINDOWS]


def decompose(menu, capture, original, traces, family, full, ranges, lanes):
    source = {}
    deltas = {}
    for mode in ("im2col","winograd"):
        source[mode] = [row for row,_,_ in block_inputs(capture,len(full),family,mode)]
        encoded = [round_independently(row,8) for row in source[mode]]
        assert [tag for tag,_ in encoded] == [r["header"] for r in traces[mode]["records"]]
        deltas[mode] = [error for _,error in encoded]
    raw = original_view(source["im2col"])
    hull = project(raw,ranges,lanes)
    reference = original["reference"]
    assert reference == [2*sum(x*w for x,w in zip(row,k,strict=True)) for k in full for row in raw]
    precedent = with_box(states(menu,reference,traces),hull)
    options = []
    for option, (_, base) in zip(menu,precedent,strict=True):
        mode = option["path"]
        trace = traces[mode]
        picks = set(trace["order"][:option["prefix"]])
        zero = (0,)*len(deltas[mode][0])
        delta = replay_residuals(mode,[r if i in picks else zero for i,r in enumerate(deltas[mode])])
        rounded = [tuple(x+y for x,y in zip(a,b,strict=True)) for a,b in zip(raw,delta,strict=True)]
        errors = project(delta,ranges,lanes)
        changed = project(rounded,ranges,lanes)
        exact_delta = [2*sum(x*w for x,w in zip(row,k,strict=True)) for k in full for row in delta]
        packed = [sum(trace["records"][i]["error"][j] for i in picks) for j in range(len(reference))]
        assert exact_delta == packed
        states_here = []
        for j,(z,x,e,new,old,dr) in enumerate(zip(reference,hull,errors,changed,base,exact_delta,strict=True)):
            assert x[0] <= z <= x[1] and e[0] <= dr <= e[1] and new[0] <= z+dr <= new[1]
            assert old[2] == relu(z+dr)-relu(z)
            inactive = max(x[1],new[1]) <= 0
            active = min(x[0],new[0]) >= 0
            inactive_h = inactive or max(z,z+e[1]) <= 0
            active_h = active or min(z,z+e[0]) >= 0
            original_bound = e if active else ((0,0) if inactive else images(x,e))
            hint_bound = e if active_h else ((0,0) if inactive_h else images((z,z),e))
            lo,hi = max(old[0],original_bound[0]),min(old[1],original_bound[1])
            lo2,hi2 = max(lo,hint_bound[0]),min(hi,hint_bound[1])
            assert lo2 <= old[2] <= hi2
            states_here.append(dict(old=old[:2],box=(lo,hi),hint=(lo2,hi2),
                                    active=active and not inactive,
                                    active_hint=active_h and not inactive_h,observed=old[2]))
        options.append((delta,states_here))
    return hull,options


def pairs(left,right,signs,ranges,lanes,events):
    a,b = signs
    output = {}
    for (i,(x,left_states)),(j,(y,right_states)) in product(enumerate(left),enumerate(right)):
        any_active = any(u["active_hint"] and v["active_hint"] for u,v in zip(left_states,right_states,strict=True))
        combined = [tuple(a*p+b*q for p,q in zip(l,r,strict=True)) for l,r in zip(x,y,strict=True)]
        supports = project(combined,ranges,lanes) if any_active else [(0,0)]*len(left_states)
        values = []
        for u,v,(lo,hi) in zip(left_states,right_states,supports,strict=True):
            result = {}
            for name in ("old","box","hint"):
                x0,x1 = sorted(a*w for w in u[name])
                y0,y1 = sorted(b*w for w in v[name])
                result[name] = x0+y0,x1+y1
            old,box,hint = result["old"],result["box"],result["hint"]
            e = a*u["observed"]+b*v["observed"]
            shared = box
            if u["active"] and v["active"]:
                events["stable_pair_coordinates"] += 1
                shared = (max(box[0],lo),min(box[1],hi))
                events["tightened_pair_coordinates"] += shared != box
            full = max(hint[0],shared[0]),min(hint[1],shared[1])
            if u["active_hint"] and v["active_hint"]:
                events["hint_pair_coordinates"] += 1
                full = max(full[0],lo),min(full[1],hi)
            events["hint_tightened_pair_coordinates"] += full != hint
            assert full[0] <= e <= full[1]
            values.append((old,box,shared,hint,full,(e,e)))
        output[i,j] = values
    return output


def costs(a,b,refs,points):
    size = len(METHODS)
    worst = [0]*size
    for p,q,ref,existing in zip(a,b,refs,points,strict=True):
        final_error = relu(existing+p[-1][0]+q[-1][0])-relu(existing)
        for i in range(size-1):
            box = p[i][0]+q[i][0],p[i][1]+q[i][1]
            bound = images(ref,box)
            assert bound[0] <= final_error <= bound[1]
            worst[i] = max(worst[i],abs(bound[0]),abs(bound[1]))
        worst[-1] = max(worst[-1],abs(final_error))
    a,b,c,d,e,f = worst
    assert a >= b >= c >= e >= f and b >= d >= e
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory/"summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    stats = Counter(basis_identities=algebra())
    totals = {}
    witnesses = {}
    for record,source in zip(report["cohorts"],cohort_inputs(spec),strict=True):
        parent,numeric,cohort,previous,traces,captures,exact = source
        menu = cohort["menu"]
        assert record["keys"] == cohort["keys"] and record["family"] == cohort["family"]
        family = record["family"]
        lanes = spec["range_lanes"]
        full,extrema = coefficients(numeric["channels_per_band"],numeric["active_outputs"],family,lanes)
        refs,options = zip(*(decompose(a,b,c,d,family,full,extrema,lanes)
                             for a,b,c,d in zip(menu,captures,exact,traces,strict=True)),strict=True)
        for name,field in (("active","active"),("active_hint","active_hint")):
            count = sum(int(value[field]) for choices in options for _,data in choices for value in data)
            assert record["active"][name] == count
            stats[name] += count
        rates = previous["rates"]
        limits = parent["result_budget_bytes"],parent["input_slots"]
        cache = {}
        for name,signs in spec["readouts"].items():
            stats_by_readout = totals.setdefault(name,Counter())
            tests = [pairs(options[i],options[i+1],signs[i:i+2],extrema,lanes,stats_by_readout) for i in (0,2)]
            point,box = join_reference([x["reference"] for x in exact],refs,signs)
            limit = previous["scales"][name]["exact"]
            assert limit == max(1<<153,max(point))
            counts = dict.fromkeys(METHODS,0)
            minima = [dict.fromkeys(METHODS) for _ in rates]
            for selection in product(*(range(len(row)) for row in menu)):
                values = costs(tests[0][selection[:2]],tests[1][selection[2:]],box,point)
                accepted = [m for m,x in zip(METHODS,values,strict=True) if x*spec["denominator"] <= limit]
                if accepted and selection not in cache:
                    cache[selection] = [numeric_service(selection,menu,limits,rate,0,0) for rate in rates]
                for m in accepted:
                    counts[m] += 1
                    for result,end in zip(minima,cache[selection],strict=True):
                        old = result[m]
                        result[m] = end if old is None else min(end,old)
                stats["certified_sequences"] += 1
            assert counts == record["counts"][name]
            assert counts["baseline"] == previous["counts"][name]["exact"]["receiver"]
            assert counts["oracle"] == previous["counts"][name]["exact"]["oracle"]
            stats_by_readout.update(counts)
            for i,(expected,reported,rate) in enumerate(zip(minima,record["best"],rates,strict=True)):
                observed = reported[name]
                assert expected == {method:answer["last"] for method,answer in observed.items()}
                assert expected["baseline"] == previous["result"][i][name]["exact"]["receiver"]["last"]
                for method, answer in observed.items():
                    selection = tuple(answer["selection"])
                    actual = costs(tests[0][selection[:2]],tests[1][selection[2:]],box,point)
                    assert actual[METHODS.index(method)]*spec["denominator"] <= limit
                    assert cache[selection][i] == answer["last"]
                stats_by_readout["timing_settings"] += 1
                for new,old in (("box","baseline"),("shared","box"),("hint","box"),
                                ("shared_hint","hint"),("shared_hint","shared")):
                    gain = expected[old]-expected[new]
                    assert gain >= 0
                    key = f"{new}_over_{old}"
                    stats_by_readout[key] += gain > 0
                    witness = f"{name}/{key}"
                    if gain > witnesses.get(witness,{"gain":0})["gain"]:
                        witnesses[witness] = dict(gain=gain,slots=expected,rate=rate,keys=cohort["keys"],family=family)
        stats["timed_replays"] += len(cache)*len(rates)
        stats["cohorts"] += 1
    summary = dict(counts=dict(stats),totals=totals,witnesses=witnesses)
    (args.directory/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
