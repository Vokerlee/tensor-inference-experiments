"""Audit causal time reserves and numerical admission on two matrix producer families."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_budgeted_issues import filter_value, integer, round_independently
from audit_conv_release_overhead_budgets import EMPTY, graph_tile
from audit_conv_shared_join import coefficients, decompose, project
from audit_conv_vector_join import images, relu
from conv_shared_join import cohort_inputs
from streamed_receiver_admission import PROTOCOL


SEED = 16
FLOOR = 1 << 153


def convolution(menu, capture, original, traces, family, source, lanes):
    full,extrema = coefficients(source["channels_per_band"],source["active_outputs"],family,lanes)
    hulls,options = decompose(menu,capture,original,traces,family,full,extrema,lanes)
    return dict(plans=[item["plan"] for item in menu],refs=hulls,exact=original["reference"],
                error=[[item["box"] for item in values] for _,values in options],
                realized=[[item["observed"] for item in values] for _,values in options],
                wide=[i for i,item in enumerate(menu) if item["prefix"]==0])


def linear(capture, family, channels, outputs, lanes, positions):
    rows = []
    for p in positions:
        side,entry = divmod(p,8)
        rows.append([integer(capture[8*c+entry][side])<<17 for c in range(channels)])
    kernel = [[filter_value(c,o,1,1,family) for c in range(channels)] for o in range(outputs)]
    extrema = [[(min(row[i:i+lanes]),max(row[i:i+lanes]))
                for i in range(0,len(row),lanes)] for row in kernel]
    envelope = project(rows,extrema,lanes)
    reference = [2*sum(x*w for x,w in zip(row,k,strict=True)) for k in kernel for row in rows]
    delta = [round_independently(row,8)[1] for row in rows]
    intervals = project(delta,extrema,lanes)
    observed = [2*sum(x*w for x,w in zip(row,k,strict=True)) for k in kernel for row in delta]
    ordered = sorted(range(4),key=lambda j:max(max(-lo,hi) for lo,hi in intervals[j::4]))
    plans = []
    errors = []
    exact = []
    for count in range(5):
        used = set(ordered[:count])
        plans.append(["gemm",[2-int(j in used) for j in range(4)],sorted(used),[0,1,2,3]])
        errors.append([images(ref,error) if i%4 in used else (0,0)
                       for i,(ref,error) in enumerate(zip(envelope,intervals,strict=True))])
        exact.append([relu(z+e)-relu(z) if i%4 in used else 0
                      for i,(z,e) in enumerate(zip(reference,observed,strict=True))])
    return dict(plans=plans,refs=envelope,exact=reference,error=errors,realized=exact,wide=[0])


def graph_advance(start, plan, limits, rate, read, fee):
    capacity,slots = limits
    mode,cuts,jobs,targets = plan
    read_end = max(start[0],start[7][-slots] if len(start[7]) >= slots else SEED)+read
    raw_ready = read_end+fee
    artificial = (raw_ready-16,*start[1:7],(),*start[8:])
    stage = dict(duration=cuts,jobs=[[at] for at in jobs],targets=targets)
    end = graph_tile(artificial,mode,stage,True,capacity,slots,rate,0,0)
    assert end[0] == raw_ready
    return (read_end,*end[1:7],(*start[7],end[4]),*end[8:])


def reserve(start, plans, length, limits, rate, slots):
    finishes = []
    for continuation in product(plans,repeat=length):
        state = start
        for plan in continuation:
            state = graph_advance(state,plan,limits,rate,slots,0)
        finishes.append(state[6])
    return min(finishes)


def rectangle_sum(current,receiving,sign):
    output = []
    for (a,b),(x,y) in zip(current,receiving,strict=True):
        u,v = sign*x,sign*y
        output.append((a+min(u,v),b+max(u,v)))
    return output


def join_quality(tiles,selection,signs):
    pairs = [zip(tile["exact"],tile["realized"][ch],strict=True) for tile,ch in zip(tiles,selection,strict=True)]
    actual,control = [],[]
    for same in zip(*pairs,strict=True):
        control.append(relu(sum(sign*relu(val) for sign,(val,_) in zip(signs,same,strict=True))))
        actual.append(relu(sum(sign*(relu(val)+err) for sign,(val,err) in zip(signs,same,strict=True))))
    return max(abs(a-b) for a,b in zip(actual,control,strict=True)),max(FLOOR,max(control))


def test_policy(tiles, key, trace, wide, signs, limits, rate, slots, denom, counters):
    plans = [tiles[0]["plans"][i] for i in tiles[0]["wide"]]
    assert all([t["plans"][i] for i in t["wide"]]==plans for t in tiles)
    state = (SEED,*EMPTY[1:])
    n = len(tiles)
    invariant = reserve(state,plans,n,limits,rate,slots)
    assert invariant == wide+SEED
    supplied = key == "supplied"
    fee = 0 if supplied else int(key)
    _,full_scale = join_quality(tiles,[tile["wide"][0] for tile in tiles],signs)
    partial = [0]*len(tiles[0]["refs"])
    error = [(0,0)]*len(partial)
    indices = []
    for where,(action,tile,sign) in enumerate(zip(trace["trace"],tiles,signs,strict=True)):
        remaining = n-where-1
        wide_arrivals = [graph_advance(state,tile["plans"][idx],limits,rate,slots,fee) for idx in tile["wide"]]
        can_pay = any(reserve(s,plans,remaining,limits,rate,slots) <= invariant for s in wide_arrivals)
        assert action["observe"] == can_pay
        if can_pay and all(x==1 for x in signs):
            partial = [z+relu(lo) for z,(lo,_) in zip(partial,tile["refs"],strict=True)]
        scale = full_scale if supplied else max(FLOOR,max(partial))
        assert scale <= full_scale
        possible = range(len(tile["plans"])) if can_pay else tile["wide"]
        candidates = []
        for i in possible:
            accumulated = rectangle_sum(error,tile["error"][i],sign) if can_pay else error
            bound = max(max(abs(x),abs(y)) for x,y in accumulated)
            if bound*denom > scale:
                continue
            next_state = graph_advance(state,tile["plans"][i],limits,rate,slots,fee if can_pay else 0)
            last = reserve(next_state,plans,remaining,limits,rate,slots)
            if last <= invariant:
                candidates.append((last,bound,i,next_state,accumulated))
            counters["candidate_projections"] += 1
        invariant,bound,i,state,error = min(candidates,key=lambda row:row[:3])
        assert action == dict(action=i,observe=can_pay,bound=bound,scale=scale,reserve=invariant-SEED)
        indices.append(i)
        counters["stream_steps"] += 1
    assert trace["last"] == state[6]-SEED <= wide
    residual,scale = join_quality(tiles,indices,signs)
    assert residual <= max(max(-a,b) for a,b in error)
    assert residual*denom <= scale
    return residual,scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory/"summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    stats = {}
    witness = {}
    counters = Counter()
    for current,data in zip(report["cohorts"],cohort_inputs(spec),strict=True):
        parent,numeric,cohort,vector,traces,captures,exact = data
        assert current["keys"] == cohort["keys"] and current["family"] == cohort["family"]
        family = current["family"]
        src = numeric["channels_per_band"],numeric["active_outputs"]
        menu = cohort["menu"]
        conv = [convolution(m,c,x,t,family,numeric,spec["range_lanes"])
                for m,c,x,t in zip(menu,captures,exact,traces,strict=True)]
        gemm = [linear(x,family,*src,spec["range_lanes"],spec["gemm_positions"]) for x in captures]
        limits = parent["result_budget_bytes"],parent["input_slots"]
        for op,tiles,read in (("conv",conv,spec["conv_read_slots"]),("gemm",gemm,spec["gemm_read_slots"])):
            for rate,case in zip(vector["rates"],current["result"][op],strict=True):
                wide = case["wide"]
                for name,signs in spec["readouts"].items():
                    group = stats.setdefault(op+"/"+name,Counter())
                    group["cases"] += 1
                    for key,record in case["settings"][name].items():
                        error,scale = test_policy(tiles,key,record,wide,signs,limits,rate,read,spec["denominator"],counters)
                        gain = wide-record["last"]
                        group[key+"/faster"] += gain>0
                        group[key+"/observed"] += sum(row["observe"] for row in record["trace"])
                        group[key+"/narrow_tiles"] += sum(row["action"] not in tile["wide"]
                                                         for row,tile in zip(record["trace"],tiles,strict=True))
                        label = f"{op}/{name}/{key}"
                        if gain > witness.get(label,{"gain":0})["gain"]:
                            witness[label] = dict(gain=gain,wide=wide,record=record,error=error,
                                                  exact_scale=scale,keys=cohort["keys"],family=family,rate=rate)
        counters["cohorts"] += 1
    summary = dict(counts=dict(counters),totals=stats,witnesses=witness)
    (args.directory/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({key:summary[key] for key in ("counts","totals")}),flush=True)


if __name__ == "__main__":
    main()
