"""Omit packet work using certified affine ReLU regions."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

from conv_budgeted_issues import biases, blocks, weights
from conv_receiver_energy import PIXELS, ceil_root, dot, inputs


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/conv-causal-omission-20261216/protocol.json"
JOINS = ("contrast", "sum")


def rounded_significand(value):
    shift = max(0, abs(value).bit_length() - 24)
    quantum = 1 << shift
    a, b = divmod(abs(value), quantum)
    if 2*b > quantum or (2*b == quantum and a % 2):
        a += 1
    return -a*quantum if value < 0 else a*quantum


def source_stats(values, centered):
    s, absolute = sum(values), sum(map(abs, values))
    dispersion = len(values) * sum(y*y for y in values) - s*s if centered else 0
    return s, absolute, dispersion


def product_interval(observed, weights_row, centered):
    signed, absolute, spread = observed
    hi, lo = max(weights_row), min(weights_row)
    positive, negative = (absolute+signed)//2, (absolute-signed)//2
    lower, upper = lo*positive-hi*negative, hi*positive-lo*negative
    if centered:
        n, center = len(weights_row), sum(weights_row)
        disp = n*sum(x*x for x in weights_row)-center*center
        radius = ceil_root(spread*disp)
        lower = max(lower, (signed*center-radius)//n)
        upper = min(upper, -(-(signed*center+radius)//n))
    return 2*lower, 2*upper


def limits(packets, observations, centered):
    output = []
    for (_, kernel, gain), moments in zip(packets, observations, strict=True):
        low, high = [], []
        for weights_row in kernel:
            a,b = product_interval(moments,weights_row,centered)
            for s in gain:
                lo, hi = sorted((s*a,s*b))
                low.append(lo)
                high.append(hi)
        output.append((low,high))
    return output


def total_bounds(packet_bounds, bias):
    return tuple([z+sum(v) for z,v in zip(bias,zip(*(item[j] for item in packet_bounds),strict=True),
                                          strict=True)] for j in (0,1))


def remember(known, low, high):
    for i, (a,b) in enumerate(zip(low,high,strict=True)):
        if known[i] is None:
            if a >= 0:
                known[i] = 1
            elif b <= 0:
                known[i] = 0


def can_omit(gain, known, sign):
    for i in range(0,len(known),2):
        a,b = gain[i%4],gain[(i+1)%4]
        x,y = known[i:i+2]
        if (a and x is None) or (b and y is None):
            return False
        if a*(x or 0) + sign*b*(y or 0):
            return False
    return True


def display(partial, mask, sign, rounded=False):
    terms = [z*m if m is not None else max(0,z) for z,m in zip(partial,mask,strict=True)]
    if rounded:
        terms = [rounded_significand(z) for z in terms]
    results = [a+sign*b for a,b in zip(terms[::2],terms[1::2],strict=True)]
    return [rounded_significand(z) for z in results] if rounded else results


def order_for(packets, name, sign):
    if name == "canonical":
        return list(range(len(packets)))
    return sorted(range(len(packets)),
                  key=lambda b: -sum(abs(g+sign*h) for g,h in zip(packets[b][2][::2],packets[b][2][1::2],strict=True)))


def execute(packets, terms, bias, initial, packet_bounds, order, group_size, sign):
    known = list(initial)
    partial = list(bias)
    if packet_bounds is not None:
        low, high = total_bounds(packet_bounds,bias)
    batches = []
    for start in range(0,len(order),group_size):
        batch = order[start:start+group_size]
        if packet_bounds is not None:
            remember(known,low,high)
        skipped = [b for b in batch if can_omit(packets[b][2],known,sign)]
        evaluated = [b for b in batch if b not in skipped]
        batches.append([evaluated,skipped])
        for b in evaluated:
            term = terms[b]
            partial = [x+y for x,y in zip(partial,term,strict=True)]
            if packet_bounds is not None:
                lower,upper = packet_bounds[b]
                low = [v+z-a for v,z,a in zip(low,term,lower,strict=True)]
                high = [v+z-a for v,z,a in zip(high,term,upper,strict=True)]
    return batches,display(partial,known,sign),display(partial,known,sign,rounded=True)


def timed(schedule, symbols, latency, issue_ticks, cfg):
    useful = [len(evaluated) for evaluated,_ in schedule if evaluated]
    baseline = latency + (sum(len(a)+len(b) for a,b in schedule)-1)*issue_ticks
    execution = sum(latency+(count-1)*issue_ticks for count in useful)
    ready = execution+len(schedule)*cfg["decision_ticks"]
    paid = ready + (symbols+cfg["symbols_per_observer_tick"]-1)//cfg["symbols_per_observer_tick"]
    return [baseline,ready,paid]


def case_results(pairs, n, family, reference, cfg):
    filters = weights(len(pairs)//8,n,family)
    operands = {mode:list(blocks(pairs,filters,n,mode)) for mode in ("im2col","winograd")}
    seen = {}
    raw = []
    for pixel, (x,_,_) in zip(PIXELS,operands["im2col"],strict=True):
        if pixel not in seen:
            seen[pixel] = source_stats(x,False)
        raw.append(seen[pixel])
    raw_boxes = limits(operands["im2col"],raw,False)
    raw_work = len(seen)*len(operands["im2col"][0][0])
    schedules = []
    for mode, packets in operands.items():
        terms = [[2*s*dot(x,w) for w in kernel for s in gain] for x,kernel,gain in packets]
        assert list(map(sum,zip(*terms,strict=True))) == reference
        range_boxes,moment_boxes = [
            limits(packets,[source_stats(x,centered) for x,_,_ in packets],centered)
            for centered in (False,True)
        ]
        for (region,bias),join in product(biases(reference).items(),JOINS):
            sign = 1 if join=="sum" else -1
            z = [a+b for a,b in zip(reference,bias,strict=True)]
            expected = display(z,[None]*len(z),sign)
            rounded = display(z,[None]*len(z),sign,rounded=True)
            early = [None]*len(z)
            remember(early,*total_bounds(raw_boxes,bias))
            policies = {
                "raw": (early,None,raw_work),
                "range": ([None]*len(z),range_boxes,sum(len(x) for x,_,_ in packets)),
                "moment": ([None]*len(z),moment_boxes,sum(len(x) for x,_,_ in packets)),
                "oracle": ([int(x>=0) for x in z],None,0),
            }
            for observer,order_name,group_size in product(cfg["observers"],("canonical","defer"),cfg["batch_sizes"]):
                initial,box,work = policies[observer]
                order = order_for(packets,order_name,sign)
                schedule, actual, rounded_partial = execute(packets,terms,bias,initial,box,order,group_size,sign)
                assert actual == expected
                skipped = sum(len(skip) for _,skip in schedule)
                drift = max(abs(a-b) for a,b in zip(rounded,rounded_partial,strict=True))
                costs = [timed(schedule,work,*rate,cfg) for rate in cfg["matrix_models"]]
                schedules.append(dict(mode=mode, region=region, join=join, observer=observer,
                                      order=order_name, group=group_size, batches=schedule, work=work,
                                      skipped=skipped, rounded_drift=drift, costs=costs))
    return schedules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    target = parser.parse_args().output
    cfg = json.loads(DATA.read_bytes())
    _, source, prior, captures = inputs()
    records = []
    for row in prior:
        if row["path"]!="im2col" or row["bits"]!=8:
            continue
        key = tuple(row["key"])
        schedules = case_results(captures[key],source["active_outputs"],row["family"],row["reference"],cfg)
        records.append(dict(key=key,family=row["family"],schedules=schedules))
    target.mkdir(exist_ok=False,parents=True)
    (target/"summary.json.gz").write_bytes(gzip.compress(json.dumps({"cases":records},sort_keys=True).encode(),mtime=0))
    print(Counter(cases=len(records)),flush=True)


if __name__ == "__main__":
    main()
