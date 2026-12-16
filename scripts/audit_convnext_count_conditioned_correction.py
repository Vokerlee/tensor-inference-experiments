"""Audit captured carrier labels, exact count tails, and normalization bounds."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction as Q
import heapq
import json
from pathlib import Path
import re

from convnext_count_conditioned_correction import DIGEST, EPS, ROOT, activation_schemes, carrier, load_protocol, policy
from partial_gram_contrast import K, N, binary, decoded, integer_units
from probe_partial_gram_contrast import inputs


def checked_scale(values):
    p = max(map(abs,values))
    if p == 0:
        return Q(1)
    s = Q(1)
    while p > 6*s:
        s *= 2
    while p <= 3*s:
        s /= 2
    return s


def nearest(value, menu):
    levels,_ = menu
    k = min(range(len(levels)),key=lambda i:(abs(abs(value)-levels[i]),i%2))
    return levels[k] if value >= 0 else -levels[k]


def check_encoding(result,source,name,context):
    base,late,cells,pairs = context
    scale = [checked_scale(source[:256]),checked_scale(source[256:])]
    assert scale==list(map(Q,result["scale"]))
    expected=[]; mask=[]; truth=[]
    indices,signs=policy(name)
    for i,x in enumerate(source):
        u=x/scale[i//256]
        state=tuple(nearest(u,menu) for menu in base)
        q=int(nearest(u,late))
        pair=pairs[indices[i]]
        if cells[state]==pair:
            predicted=pair[0] if signs[i]==1 else pair[1]
            mask.append(i)
        else:
            predicted=q
        expected.append(predicted)
        truth.append(q)
    assert expected==result["code"] and truth==result["ideal_code"] and mask==result["mask"]
    return scale,signs


def project(w,q,scale):
    out=[]
    for row in w:
        ends = [sum(row[i]*q[i] for i in range(start,stop)) for start,stop in ((0,256),(256,K))]
        out.append(sum(2*e*s/min(scale) for e,s in zip(ends,scale,strict=True)))
    return [int(v) for v in out]


def interval(a,b):
    return -sum(max(-v,0) for v in a),sum(max(v,0) for v in b)


def mask_intervals(w,mask,signs,scale):
    coefficient=[2*int(scale[i//256]/min(scale))*signs[i] for i in mask]
    per_row=[[row[i]*k for i,k in zip(mask,coefficient,strict=True)] for row in w]
    return [interval(row,row) for row in per_row]


def verify_receiver(record,raw,ideal,expected,unit,taus,move):
    measured = [tuple(row) for row in record["delta"]]
    assert measured == expected
    assert all(lo <= p-q <= hi for p,q,(lo,hi) in zip(ideal,raw,measured,strict=True))
    center = [Q(z)+Q(lo+hi,2) if move else Q(z) for z,(lo,hi) in zip(raw,measured,strict=True)]
    assert record["candidate"] == center
    R = sum(max((z+lo-c)**2,(z+hi-c)**2) for z,(lo,hi),c in zip(raw,measured,center,strict=True))
    A = sum(v*v for v in center)
    V = sum(v*v for v in ideal)
    T = sum(a*b for a,b in zip(center,ideal,strict=True))
    delta = EPS*EPS/(unit*unit)
    clamp = A > R+delta and (A-R-delta)**2 > 4*R*delta
    certified = [clamp and R <= A*(1-t*t) for t in taus]
    actual = [min(A,V)>delta and T>0 and T*T>=t*t*A*V for t in taus]
    assert record["clamp"]==clamp and record["radius_squared"]==R
    assert record["certified"]==certified and record["actual"]==actual


def groups_by_size(size,signs):
    pools=defaultdict(list)
    for i,sign in enumerate(signs):
        panel,local=divmod(i,256)
        pools[panel,local//size,sign].append(i)
    return pools


def pooled_intervals(w,scale,groups,active):
    factors=[2*int(step/min(scale)) for step in scale]
    expected={"exact":[],"dyadic":[],"max":[]}
    for row in w:
        totals={kind:[0,0] for kind in expected}
        for (panel,_,sign),columns in groups.items():
            count=active.intersection(columns)
            if not count:
                continue
            n=len(count)
            cap=min(len(columns),1<<(n-1).bit_length())
            candidates=[row[i]*sign*factors[panel] for i in columns]
            for k,possibilities in enumerate(([-v for v in candidates], candidates)):
                values=[max(0,v) for v in possibilities]
                totals["exact"][k]+=sum(heapq.nlargest(n,values))
                totals["dyadic"][k]+=sum(heapq.nlargest(cap,values))
                totals["max"][k]+=n*max(values)
        for mode,(minus,plus) in totals.items():
            expected[mode].append((-minus,plus))
    return expected


def check_layout(row,w,scales,flags,signs,raw,ideal,unit,taus):
    size=row["size"]
    groups=groups_by_size(size,signs)
    active=set(flags)
    n_active=sum(bool(active.intersection(cols)) for cols in groups.values())
    expected=pooled_intervals(w,scales,groups,active)
    assert row["modes"].keys()==expected.keys()
    knots_count = sum((len(cols)-1).bit_length()+1 for cols in groups.values())
    counts={"max":2*N*len(groups),"dyadic":2*N*knots_count,"exact":2*N*K}
    cost={"groups":len(groups),"active_groups":n_active,"per_output_table_reads":2*n_active,
          "fp32_auxiliary_bytes":{k:4*v for k,v in counts.items()},"entries":counts,"count_checks":K,
          "correction_shift_adds":2*N*n_active,"max_mode_count_products":2*N*n_active}
    assert row["cost"]==cost
    for name,value in row["modes"].items():
        verify_receiver(value,raw,ideal,expected[name],unit,taus,True)
    return expected


def reject(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("corrupted evidence was accepted")


def cases_match(actual,expected):
    assert set(actual)==set(expected)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args=parser.parse_args()
    spec=load_protocol(); context=carrier(spec)
    taus=list(map(Q,re.findall(r"\d+/\d+",spec["receiver"])))
    found={}
    with (args.directory/"cases.jsonl").open() as stream:
        for line in stream:
            row=json.loads(line)
            key=tuple(row[n] for n in ("layer","domain","index","scheme"))
            assert key not in found
            found[key]=row
    expected=set(); controls=False; counts=Counter()
    for layer,words,rows,indices in inputs(ROOT):
        flat,exponent=integer_units(decoded(word) for row in words for word in row)
        weights=[flat[i*K:(i+1)*K] for i in range(N)]
        for domain,index,scheme,source in activation_schemes(rows,indices,spec):
            key=layer,domain,index,scheme
            expected.add(key)
            record=found[key]
            scale,signs=check_encoding(record,source,scheme,context)
            raw,ideal=(project(weights,record[k],scale) for k in ("code","ideal_code"))
            assert raw==record["raw"] and ideal==record["ideal"]
            unit=binary(exponent)*min(scale)/2
            assert unit==Q(record["unit"])
            flags=record["mask"]
            actual=mask_intervals(weights,flags,signs,scale)
            verify_receiver(record["raw_guard"],raw,ideal,actual,unit,taus,False)
            verify_receiver(record["mask_center"],raw,ideal,actual,unit,taus,True)
            assert record["cost"]=={"active_columns":len(flags),"per_output_column_reads":len(flags),
                                    "column_fp32_auxiliary_bytes":4*N*K,"shift_adds":N*len(flags)}
            assert [g["size"] for g in record["grouped"]]==spec["physical_group_sizes"]
            for group in record["grouped"]:
                pooled=check_layout(group,weights,scale,flags,signs,raw,ideal,unit,taus)
                for name,intervals in pooled.items():
                    assert all(lo<=a<=b<=hi for (lo,hi),(a,b) in zip(intervals,actual,strict=True))
            if not controls:
                reject(lambda: check_encoding(dict(record,ideal_code=[99,*record["ideal_code"][1:]]),source,scheme,context))
                first=record["grouped"][0]["modes"]["exact"]
                first_bounds=pooled_intervals(weights,scale,groups_by_size(record["grouped"][0]["size"],signs),set(flags))["exact"]
                reject(lambda: verify_receiver(dict(first,delta=[[first["delta"][0][0]+2,first["delta"][0][1]],*first["delta"][1:]]),raw,ideal,first_bounds,unit,taus,True))
                reject(lambda: verify_receiver(dict(record["mask_center"],certified=[not record["mask_center"]["certified"][0],*record["mask_center"]["certified"][1:]]),raw,ideal,actual,unit,taus,True))
                controls=True
            counts[domain]+=1
    cases_match(found,expected)
    reject(lambda: cases_match(list(found)[1:],expected))
    assert controls
    audit={"status":"complete","protocol_sha256":DIGEST,"counts":dict(counts),"cases":len(found),"controls":spec["controls"]}
    (args.directory/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit))


if __name__=="__main__":
    main()
