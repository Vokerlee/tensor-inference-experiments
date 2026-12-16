"""Independently replay causal skip decisions and their cost model."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from math import gcd, isqrt
from pathlib import Path

from audit_conv_budgeted_issues import block_inputs
from conv_receiver_energy import PIXELS, inputs


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/conv-causal-omission-20261216/protocol.json"


def vector_bounds(x, row, moment):
    lo, hi = min(row), max(row)
    positive = sum(z for z in x if z>0)
    negative = sum(z for z in x if z<0)
    lower = lo*positive + hi*negative
    upper = hi*positive + lo*negative
    if moment:
        n = len(x)
        sx, sw = sum(x),sum(row)
        xenergy = sum((n*z-sx)**2 for z in x)//n
        wenergy = sum((n*z-sw)**2 for z in row)//n
        square = xenergy*wenergy
        floor = isqrt(square)
        ceiling = floor + int(floor**2 != square)
        lower = max(lower,(sx*sw-ceiling)//n)
        upper = min(upper,-(-(sx*sw+ceiling)//n))
    return 2*lower,2*upper


def precompute(packets):
    terms, intervals = [], {}
    for packet, (x, weights, gain) in enumerate(packets):
        coordinates = []
        moments = {label:([],[]) for label in ("range","moment")}
        for coefficients in weights:
            exact = 2*sum(a*b for a,b in zip(x,coefficients,strict=True))
            for scale in gain:
                coordinates.append(scale*exact)
            for label,(lows,highs) in moments.items():
                low,high = vector_bounds(x,coefficients,label=="moment")
                for scale in gain:
                    a,b = sorted((scale*low,scale*high))
                    assert a <= scale*exact <= b
                    lows.append(a)
                    highs.append(b)
        terms.append(coordinates)
        for label,ends in moments.items():
            intervals.setdefault(label,[]).append(ends)
    return terms,intervals


def round_p24(x):
    drop = max(0,abs(x).bit_length()-24)
    if not drop:
        return x
    y = abs(x)
    high = y >> drop
    halfway = 1 << (drop-1)
    residue = y - (high << drop)
    if residue>halfway or (residue==halfway and high & 1):
        high += 1
    return (high if x>=0 else -high) << drop


def reduce_pair(pre, sign):
    return [pre[i]+sign*pre[i+1] for i in range(0,len(pre),2)]


def select_mask(lower,upper,known):
    for i,(l,h) in enumerate(zip(lower,upper,strict=True)):
        if known[i] is None:
            known[i] = True if l>=0 else False if h<=0 else None


def raw_profile(packets):
    observed = [x for vector,_,_ in packets for x in vector]
    minimum,maximum = min(observed),max(observed)
    step = gcd(*observed)
    grid = step & -step
    bounds = []
    for _,kernel,gain in packets:
        lows,highs = [],[]
        for row in kernel:
            low = 2*sum(w*(minimum if w>=0 else maximum) for w in row)
            high = 2*sum(w*(maximum if w>=0 else minimum) for w in row)
            for coefficient in gain:
                a,b = sorted((coefficient*low,coefficient*high))
                lows.append(a)
                highs.append(b)
        bounds.append((lows,highs))
    return grid,max(-minimum,maximum),bounds


def model_limits(packets, grid, radius):
    count = len(packets[0][1])*4
    steps = [0]*count
    caps = [0]*count
    for _,matrix,gain in packets:
        for col,row in enumerate(matrix):
            part = gcd(*row)
            for i,s in enumerate(gain):
                position = 4*col+i
                caps[position] += 2*abs(s)*radius*sum(map(abs,row))
                factor = 2*abs(s)*grid*(part & -part)
                steps[position] = gcd(steps[position],factor)
    return caps,steps


def rounding_cut(caps,steps,bias):
    magnitudes = [cap+abs(z) for cap,z in zip(caps,bias,strict=True)]
    allowed = []
    for cap, step, z in zip(magnitudes,steps,bias,strict=True):
        merged = gcd(z,step)
        multiple = merged & -merged
        allowed.append(cap<=multiple*(1<<24))
    return magnitudes,allowed


def finite_bound(packets,batches,magnitudes,allowed,known):
    omitted = [packet for _,skipped in batches for packet in skipped]
    caps = [0 if x.bit_length()<=24 else 2**(x.bit_length()-25) for x in magnitudes]
    bounds = []
    for i in range(0,len(known),2):
        active = [j for j in (i,i+1) if known[j] and not allowed[j]
                  and any(packets[k][2][j%4]!=0 for k in omitted)]
        if active:
            max_return = sum(magnitudes[i:i+2])+sum(caps[i:i+2])
            end_round = 0 if max_return.bit_length()<=24 else 2**(max_return.bit_length()-24)
            bounds.append(2*sum(caps[j] for j in active)+end_round)
    return max(bounds,default=0)


def replay(record, packets, terms, intervals, raw_intervals, ingress, limits, reference, cfg, counts):
    observer = record["observer"]
    sign = -1 if record["join"]=="contrast" else 1
    bias = [0]*len(reference) if record["region"]=="relu" else [-reference[4*(i//4)+1] for i in range(len(reference))]
    full = [a+b for a,b in zip(reference,bias,strict=True)]
    pending = intervals.get(observer)
    expected = reduce_pair([max(0,x) for x in full],sign)
    fp_expected = list(map(round_p24,reduce_pair([max(0,round_p24(x)) for x in full],sign)))
    known = [None]*len(full)
    taken = list(bias)
    magnitudes,allowed = rounding_cut(*limits,bias)
    strict = record["cut"]=="per_coordinate"
    assert all(abs(z)<=cap and (not safe or z==round_p24(z))
               for z,cap,safe in zip(full,magnitudes,allowed,strict=True))
    if observer=="oracle":
        select_mask(full,full,known)
    elif observer in ("raw","ingress"):
        observed = raw_intervals if observer=="raw" else ingress
        low,high = [[a+sum(p[j][i] for p in observed) for i,a in enumerate(bias)] for j in (0,1)]
        select_mask(low,high,known)
    else:
        rem_lo,rem_hi = [[sum(p[j][i] for p in pending) for i in range(len(full))] for j in (0,1)]
    order = list(range(len(packets)))
    if record["order"]=="defer":
        def gain_score(b):
            axes = packets[b][-1]
            return sum(abs(axes[i]+sign*axes[i+1]) for i in (0,2))
        order.sort(key=gain_score,reverse=True)
    total_size = record["group"]
    count = 0
    for start, (executed,skipped) in zip(range(0,len(order),total_size),record["batches"],strict=True):
        if pending is not None:
            low = [a+b for a,b in zip(taken,rem_lo,strict=True)]
            high = [a+b for a,b in zip(taken,rem_hi,strict=True)]
            assert all(a<=v<=b for a,v,b in zip(low,full,high,strict=True))
            select_mask(low,high,known)
        assert not any((k is True and z<0) or (k is False and z>0) for z,k in zip(full,known,strict=True))
        dismissed,retained = [],[]
        for packet in order[start:start+total_size]:
            can_cancel = True
            gain = packets[packet][-1]
            for i in range(0,len(full),2):
                a,b = gain[i%4],gain[(i+1)%4]
                if (known[i] is None and a!=0) or (known[i+1] is None and b!=0):
                    can_cancel = False
                elif strict and ((a and known[i] and not allowed[i]) or
                                 (b and known[i+1] and not allowed[i+1])):
                    can_cancel = False
                else:
                    can_cancel &= a*bool(known[i])+sign*b*bool(known[i+1])==0
            (dismissed if can_cancel else retained).append(packet)
        assert dismissed==skipped and retained==executed
        for packet in skipped:
            for i in range(0,len(full),2):
                a,b = terms[packet][i:i+2]
                assert known[i] is not None or a==0
                assert known[i+1] is not None or b==0
                assert a*bool(known[i])+sign*b*bool(known[i+1])==0
        count += len(dismissed)
        for packet in retained:
            for i,term in enumerate(terms[packet]):
                taken[i] += term
                if pending is not None:
                    rem_lo[i] -= pending[packet][0][i]
                    rem_hi[i] -= pending[packet][1][i]
        counts["checked_batches"] += 1
    affine = [z if k is True else 0 if k is False else max(0,z) for z,k in zip(taken,known,strict=True)]
    assert reduce_pair(affine,sign)==expected
    fp = list(map(round_p24,reduce_pair(list(map(round_p24,affine)),sign)))
    assert record["rounded_drift"]==max(abs(a-b) for a,b in zip(fp_expected,fp,strict=True))
    ceiling = finite_bound(packets,record["batches"],magnitudes,allowed,known)
    assert record["rounded_drift"] <= record["rounded_bound"] == ceiling
    if strict:
        assert fp==fp_expected and ceiling==0
    assert record["skipped"]==count
    work = (len(set(PIXELS))*256 if observer in ("raw","ingress") else 0 if observer=="oracle"
            else sum(len(x) for x,_,_ in packets))
    assert work==record["work"]
    for (latency,gap),expected_cost in zip(cfg["matrix_models"],record["costs"],strict=True):
        clock = 0
        for executed,_ in record["batches"]:
            clock += cfg["decision_ticks"]
            if executed:
                clock += latency
                for _ in executed[1:]:
                    clock += gap
        scan = -(-work//cfg["symbols_per_observer_tick"])
        assert expected_cost==[latency+(len(packets)-1)*gap,clock,clock+scan]
    counts["schedules"] += 1


def aggregate(case, schedules, cfg, totals, samples, amplitude):
    for schedule in schedules:
        mode,family = schedule["mode"],case["family"]
        region,join,observer,order,group = (schedule[key] for key in ("region","join","observer","order","group"))
        key = f"{mode}/{family}/{region}/{join}/{observer}/{order}/{group}/{schedule['cut']}"
        totals[key+"/cases"] += 1
        skip = schedule["skipped"]
        totals[key+"/skipped_packets"] += skip
        totals[key+"/cases_with_skip"] += skip>0
        if skip:
            totals[key+"/cases_with_p24_drift"] += schedule["rounded_drift"]>0
            totals[key+"/certified_p24_budget"] += schedule["rounded_bound"] * (1<<20) <= amplitude
        if skip and observer!="oracle" and schedule["cut"]=="fused":
            sample_key = f"{mode}/{region}/{join}/{observer}"
            current = samples.get(sample_key)
            if current is None or skip>current["schedule"]["skipped"]:
                samples[sample_key] = dict(key=case["key"],family=family,schedule=schedule)
        for (latency,gap),(baseline,ready,paid) in zip(cfg["matrix_models"],schedule["costs"],strict=True):
            tag = f"{key}/{latency},{gap}"
            for observation,value in [("ready",ready),("on_path",paid)]:
                totals[f"{tag}/{observation}/faster"] += value<baseline
                totals[f"{tag}/{observation}/slower"] += value>baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    target = parser.parse_args().directory
    cfg = json.loads(DATA.read_bytes())
    payload = json.loads(gzip.decompress((target/"summary.json.gz").read_bytes()))
    _,source,prior,captures = inputs()
    expected = [r for r in prior if r["path"]=="im2col" and r["bits"]==8]
    counts,totals,samples = Counter(),Counter(),{}
    for old,case in zip(expected,payload["cases"],strict=True):
        assert (case["key"],case["family"])==(old["key"],old["family"])
        packets = {mode:list(block_inputs(captures[tuple(old["key"])],source["active_outputs"],old["family"],mode))
                   for mode in ("im2col","winograd")}
        prepared = {mode:precompute(data) for mode,data in packets.items()}
        grid,maximum,ingress = raw_profile(packets["im2col"])
        cap = {mode:model_limits(data,grid,maximum*(4 if mode=="winograd" else 1))
               for mode,data in packets.items()}
        axes = product(("im2col","winograd"),("relu","threshold"),("contrast","sum"),
                       cfg["observers"],("canonical","defer"),cfg["batch_sizes"],cfg["rounding_cuts"])
        for identity,schedule in zip(axes,case["schedules"],strict=True):
            assert identity==tuple(schedule[key] for key in ("mode","region","join","observer","order","group","cut"))
            mode = schedule["mode"]
            terms,intervals = prepared[mode]
            replay(schedule,packets[mode],terms,intervals,prepared["im2col"][1]["range"],ingress,cap[mode],
                   old["reference"],cfg,counts)
        aggregate(case,case["schedules"],cfg,totals,samples,old["amplitude"])
        counts["cases"] += 1
    assert 2 - 1 == ((1<<25)+2)-((1<<25)+1)
    assert round_p24((1<<25)+2)-round_p24((1<<25)+1)==0
    counts["p24_counterexample"] = 1
    result = dict(counts=counts,totals=totals,samples=samples)
    (target/"audit.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(counts,sort_keys=True),flush=True)


if __name__ == "__main__":
    main()
