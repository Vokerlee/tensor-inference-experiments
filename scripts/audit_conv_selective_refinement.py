"""Verify optimistic endpoint bounds, subset optima, and the paid fallback."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import combinations_with_replacement, product
import json
from pathlib import Path

from audit_conv_budgeted_issues import block_inputs
from audit_conv_observed_scale_service import archive_json, checked
from audit_conv_release_overhead_budgets import EMPTY, graph_tile
from audit_conv_shared_join import coefficients, decompose, masses, original_view, project
from audit_conv_vector_join import images, join_reference, relu
from conv_relu_information import input_records
from conv_selective_refinement import PROTOCOL


def optimistic(rows, extrema, coarse, fine):
    child = coarse//fine
    result = []
    posneg = [masses(row,coarse) for row in rows]
    for kernel in extrema:
        lo_hi = [(max(a for a,_ in kernel[i:i+child]),min(b for _,b in kernel[i:i+child]))
                 for i in range(0,len(kernel),child)]
        for row in posneg:
            result.append((
                2*sum(a*p+b*n for (p,n),(a,b) in zip(row,lo_hi,strict=True)),
                2*sum(b*p+a*n for (p,n),(a,b) in zip(row,lo_hi,strict=True)),
            ))
    return result


def extremal_difference(reference, endpoints):
    lo,hi = endpoints
    a,b = reference
    # The reference endpoints are directed: an optimistic pair can
    # cross. Evaluate the oriented laws instead of sorting or taking
    # an extremum over the pair.
    lower = min(lo,relu(a+lo)) if lo >= 0 else -min(-lo,relu(b))
    upper = min(hi,relu(b+hi)) if hi >= 0 else -min(-hi,relu(a))
    return lower,upper


def audit_small_bounds():
    coefficients = tuple(combinations_with_replacement(range(-2,3),2))
    changes = tuple(combinations_with_replacement(range(-2,3),2))
    checked = 0
    for (a,b),(c,d),p,n in product(coefficients,coefficients,range(3),range(3)):
        for left_pos,left_neg in product(range(p+1),range(n+1)):
            refined = (2*(a*left_pos+c*(p-left_pos)-b*left_neg-d*(n-left_neg)),
                       2*(b*left_pos+d*(p-left_pos)-a*left_neg-c*(n-left_neg)))
            hopeful = optimistic([(left_pos,-left_neg,p-left_pos,left_neg-n)],
                                 [[(a,b),(c,d)]],4,2)[0]
            assert hopeful[0] >= refined[0] and hopeful[1] <= refined[1]
            for error in changes:
                true = images(refined,error)
                directed = extremal_difference(hopeful,error)
                assert directed[0] >= true[0] and directed[1] <= true[1]
                checked += 1
    return checked


def leaf_options(menu, capture, original, traces, family, source, spec):
    channels,outputs = source["channels_per_band"],source["active_outputs"]
    coarse,fine = spec["range_lanes"],spec["selective_lanes"]
    full,left = coefficients(channels,outputs,family,coarse)
    _,right = coefficients(channels,outputs,family,fine)
    box,records = decompose(menu,capture,original,traces,family,full,left,coarse)
    direct = [row for row,_,_ in block_inputs(capture,outputs,family,"im2col")]
    raw = original_view(direct)
    small = project(raw,right,fine)
    estimate = optimistic(raw,right,coarse,fine)
    result = []
    for residual,vector in records:
        local = []
        for origin,ref,expect,err,existing in zip(box,small,estimate,project(residual,left,coarse),vector,strict=True):
            c0,c1 = origin
            base = existing["box"]
            actual = existing["observed"]
            target = max(c0,ref[0]),min(c1,ref[1])
            feasible = max(c0,expect[0]),min(c1,expect[1])
            true0,true1 = images(target,err)
            opt0,opt1 = extremal_difference(feasible,err)
            fine_box = max(base[0],true0),min(base[1],true1)
            hopeful = max(base[0],opt0),min(base[1],opt1)
            assert fine_box[0] <= actual <= fine_box[1]
            assert fine_box[0] <= hopeful[0] and hopeful[1] <= fine_box[1]
            local.append((base,fine_box,hopeful))
        result.append(tuple(local))
    return box,result


def priced(sequence,mask,menu,limits,service,price):
    capacity,slots = limits
    state = EMPTY
    for i,index in enumerate(sequence):
        mode,cuts,jobs,targets = menu[i][index]["plan"]
        raw = max(state[0],state[7][-slots] if len(state[7]) >= slots else 0)+16
        delay = price if mask & (1<<i) else 0
        # The dependency graph advances a virtual bank clock to delay the
        # mode entry, then restores the true common-source read timestamp.
        shadow = (max(state[0],raw+delay-16),*state[1:])
        action = dict(duration=cuts,jobs=[[at] for at in jobs],targets=targets)
        result = graph_tile(shadow,mode,action,True,capacity,slots,service,0,0)
        assert result[0] == raw+delay
        state = (raw,*result[1:])
    return state[6]


def tables(left,right,coeffs):
    result = {}
    a,b = coeffs
    for i,x in enumerate(left):
        for j,y in enumerate(right):
            cells = []
            for u,v in zip(x,y,strict=True):
                first = [row if a==1 else (-row[1],-row[0]) for row in u]
                second = [row if b==1 else (-row[1],-row[0]) for row in v]
                cells.append(tuple((l[0]+r[0],l[1]+r[1]) for l,r in product(first,second)))
            result[i,j] = cells
    return result


def valid(left,right,refs,selector,which,limit):
    dims = [which if selector & (1<<i) else 0 for i in range(4)]
    i,j = 3*dims[0]+dims[1],3*dims[2]+dims[3]
    for observed,a,b in zip(refs,left,right,strict=True):
        endpoints = a[i][0]+b[j][0],a[i][1]+b[j][1]
        lower,upper = extremal_difference(observed,endpoints)
        if max(-lower,upper) > limit:
            return False
    return True


def numeric_masks(menu,precomputed,refs,limit):
    result = {}
    for selection in product(*(range(len(row)) for row in menu)):
        a,b = precomputed[0][selection[:2]],precomputed[1][selection[2:]]
        if valid(a,b,refs,0,1,limit):
            result[selection] = (1<<16)-1,(1<<16)-1
            continue
        masks = []
        for case in (1,2):
            candidates = 0
            if valid(a,b,refs,15,case,limit):
                candidates |= 1<<15
                for m in range(1,15):
                    candidates |= int(valid(a,b,refs,m,case,limit)) << m
            masks.append(candidates)
        assert masks[0] & masks[1] == masks[0]
        result[selection] = tuple(masks)
    return result


def complete_frontier(masks,menu,limits,service,price,counters):
    observe = {}

    def time(seq,mask):
        key = seq,mask
        if key not in observe:
            observe[key] = priced(seq,mask,menu,limits,service,price)
        return observe[key]

    def plan(seq,mask):
        return time(seq,mask),mask.bit_count(),mask,seq

    coarse = min(plan(s,0) for s,(real,_) in masks.items() if real & 1)
    actual = coarse
    optimistic_by_mask = {0:coarse}
    for seq,(real,optimistic) in masks.items():
        if not optimistic or time(seq,0) >= coarse[0]:
            continue
        for mask in range(1,16):
            if optimistic >> mask & 1:
                take = plan(seq,mask)
                optimistic_by_mask[mask] = min(optimistic_by_mask.get(mask,coarse),take)
            if real >> mask & 1:
                actual = min(actual,plan(seq,mask))
    possible = min(optimistic_by_mask.values())
    guarded = coarse
    for m,witness in optimistic_by_mask.items():
        if witness[0] >= coarse[0]:
            continue
        for s,(real,_) in masks.items():
            if real & 1 and time(s,0) == coarse[0] and time(s,m) == coarse[0]:
                guarded = min(guarded,witness)
                break

    def execute(picked):
        return min(plan(s,picked) for s,(real,_) in masks.items() if real >> picked & 1)

    selected = execute(possible[2])
    safeguarded = execute(guarded[2])
    assert safeguarded[0] <= coarse[0]
    full = min(plan(s,15) for s,(real,_) in masks.items() if real >> 15 & 1)
    counters["timing_replays"] += len(observe)
    return dict(baseline=coarse,best=actual,optimistic=possible,policy=selected,
                guarded=safeguarded,full=full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory/"summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    prior = archive_json(checked(spec,"information_evidence"),"summary.json.gz")
    assert prior["protocol_sha256"] == sha256(checked(spec,"information_protocol").read_bytes()).hexdigest()
    totals = {}
    witnesses = {}
    counters = Counter(bound_controls=audit_small_bounds())
    for current,((source,_),old) in zip(report["cohorts"],zip(input_records(spec),prior["cohorts"],strict=True),strict=True):
        parent,numeric,cohort,vector,traces,captures,exact = source
        assert current["keys"] == cohort["keys"] == old["keys"] and current["family"] == cohort["family"] == old["family"]
        family = current["family"]
        limits = parent["result_budget_bytes"],parent["input_slots"]
        menu = cohort["menu"]
        box,options = zip(*(leaf_options(a,b,c,d,family,numeric,spec)
                            for a,b,c,d in zip(menu,captures,exact,traces,strict=True)),strict=True)
        for name,signs in spec["readouts"].items():
            _,refs = join_reference([x["reference"] for x in exact],box,signs)
            limit = vector["scales"][name]["exact"]//spec["denominator"]
            pairs = [tables(options[i],options[i+1],signs[i:i+2]) for i in (0,2)]
            masks = numeric_masks(menu,pairs,refs,limit)
            counts = dict(coarse=sum(bool(a&1) for a,b in masks.values()),
                          fine_full=sum(bool(a>>15) and not a&1 for a,b in masks.values()),
                          hope_full=sum(bool(b>>15) and not b&1 for a,b in masks.values()))
            counters["choice_sequences"] += len(masks)
            assert counts == current["counts"][name]
            assert counts["coarse"] == old["counts"][name]["box"]
            assert counts["coarse"]+counts["fine_full"] == old["counts"][name]["G2"]
            stats = totals.setdefault(name,Counter())
            stats.update(counts)
            for record,rate,previous in zip(current["settings"][name],vector["rates"],old["best"],strict=True):
                replay = complete_frontier(masks,menu,limits,rate,spec["charge_slots"],counters)
                assert json.dumps(record,sort_keys=True) == json.dumps(replay,sort_keys=True)
                base = replay["baseline"][0]
                assert base == previous[name]["box/0"]["last"]
                assert replay["full"][0] == previous[name]["G2/8"]["last"]
                stats["service_cases"] += 1
                stats["screen_skip"] += replay["optimistic"][0] == base
                stats["unavailable_profitable_option"] += (
                    replay["optimistic"][0] < base and replay["best"][0] == base
                )
                for mode in ("full","best","policy","guarded"):
                    finish,_,mask,_ = replay[mode]
                    stats[f"{mode}_faster"] += finish < base
                    stats[f"{mode}_slower"] += finish > base
                    stats[f"{mode}_observed"] += mask.bit_count()
                    key = f"{name}/{mode}"
                    if base-finish > witnesses.get(key,{"gain":0})["gain"]:
                        witnesses[key] = dict(gain=base-finish,plans=replay,keys=cohort["keys"],family=family,rate=rate)
                stats["best_faster_than_eager"] += replay["best"][0] < min(base,replay["full"][0])
        counters["cohorts"] += 1
    summary = dict(counts=dict(counters),totals=totals,witnesses=witnesses)
    (args.directory/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
