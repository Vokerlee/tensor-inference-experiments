"""Verify native carrier lifts and angular primal, dual, and packing claims."""

import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
import json
from math import isqrt
from pathlib import Path
import struct

from audit_convnext_count_conditioned_correction import check_encoding, nearest
from convnext_carrier_angular_feasibility import DIGEST, ERROR, MASS, load_protocol, parent_rows
from convnext_count_conditioned_correction import activation_schemes, carrier, load_protocol as load_parent, policy
from partial_gram_contrast import K, N, binary, decoded, integer_units
from probe_partial_gram_contrast import ROOT, inputs


def inner(a,b):
    return sum(u*v for u,v in zip(a,b,strict=True))


def check_lifts(case,source,scales,context,table):
    base,late,cells,pairs=context
    choice,_=policy(case["scheme"])
    for i in case["mask"]:
        scale=scales[i//256]
        pair=pairs[choice[i]]
        expected=tuple(nearest(source[i]/scale,levels) for levels in base)
        assert cells[expected]==pair
        lifts=table[','.join(map(str,pair))]
        for value,want in zip(lifts,pair,strict=True):
            x=Q(value)
            exact=x*scale
            word=struct.unpack('>I',struct.pack('>f',float(exact)))[0]
            assert word%65536==0 and decoded(word)==exact and 3<abs(x)<=6
            assert tuple(nearest(x,levels) for levels in base)==expected and nearest(x,late)==want


def alternatives(w,exp,case,scales,pairs):
    unit = binary(exp)*min(scales)/2
    multiply=[int(2*scales[i//256]/min(scales)) for i in range(K)]
    indices,_=policy(case["scheme"])
    mask=case["mask"]
    low_code=case["ideal_code"].copy()
    for i in mask:
        low_code[i]=pairs[indices[i]][0]
    expected=[inner(row,[v*s for v,s in zip(low_code,multiply,strict=True)]) for row in w]
    step=[tuple(row[i]*multiply[i] for row in w) for i in mask]
    assert Q(case["unit"])==unit
    return expected,step,unit


def product_corner(low,steps,mask):
    return [v+sum(row[j] for i,row in enumerate(steps) if mask>>i&1) for j,v in enumerate(low)]


def angle_ok(candidate,reference,t,clamp2):
    a,b,p=inner(candidate,candidate),inner(reference,reference),inner(candidate,reference)
    return min(a,b)>clamp2 and p>0 and p*p>=t*t*a*b


def incompatible(a,b,t,clamp2):
    aa,bb,u=inner(a,a),inner(b,b),inner(a,b)
    limit=2*t*t-1
    return min(aa,bb)>clamp2 and (u<=0 or u*u<limit*limit*aa*bb)


def check_fiber(row,ids,vertices,thresholds,clamp2):
    assert set(row["vertices"])==set(ids) and len(ids)==len(row["vertices"])
    points=[vertices[i] for i in row["vertices"]]
    lengths=[inner(p,p) for p in points]
    if min(lengths)>clamp2:
        b=row["b"]
        assert 0<b<4096 and max(lengths) <= (ERROR*(1<<b))**2
        weights=row["weights"]
        assert len(weights)==len(points) and min(weights)>=0 and sum(weights)==MASS
        unit_coefficients=[]
        for length,weight in zip(lengths,weights,strict=True):
            k=isqrt((1<<(2*b))//length)
            assert length*k*k<=1<<(2*b) and length*(k+1)**2>1<<(2*b)
            unit_coefficients.append(k*weight)
        q=[inner(unit_coefficients,values) for values in zip(*points,strict=True)]
        norm=inner(q,q)
        fails=[norm<(t-ERROR)**2*(MASS<<b)**2 for t in thresholds]
    else:
        assert row["b"]==0 and row["weights"]==[]
        q=[]
        fails=[False]*len(thresholds)
    mean=[sum(v) for v in zip(*points,strict=True)]
    valid=[any(all(angle_ok(c,p,t,clamp2) for p in points) for c in ([mean,q] if q else [mean])) for t in thresholds]
    conflicts=[any(incompatible(a,b,t,clamp2) for a,b in combinations(points,2)) for t in thresholds]
    assert row["certified"]==valid and row["excluded"]==fails and row["pair"]==conflicts


def check_sparse(record,case,low,steps,thresholds,clamp2,corrupt):
    n=len(steps)
    points=[product_corner(low,steps,i) for i in range(1<<n)]
    assert record["kind"]=="sparse" and record["vertices"]==len(points)
    assert record["raw_all"]==[all(angle_ok(case["raw"],y,t,clamp2) for y in points) for t in thresholds]
    assert record["midpoint_all"]==[all(angle_ok(case["mask_center"]["candidate"],y,t,clamp2) for y in points) for t in thresholds]
    table={}
    for obj in record["fibers"]:
        k=(obj["fixed"],obj["revealed"])
        assert k not in table
        table[k]=obj
    keys={(fixed,v&fixed) for fixed in range(1<<n) for v in range(1<<n)}
    assert keys==table.keys()
    for (fixed,reveal),entry in table.items():
        ids=[i for i in range(1<<n) if i&fixed==reveal]
        check_fiber(entry,ids,points,thresholds,clamp2)
        if corrupt:
            bad=[not entry["certified"][0],*entry["certified"][1:]]
            rejected(lambda: check_fiber(dict(entry,certified=bad),ids,points,thresholds,clamp2))
            corrupt=False
    lower=[]; upper=[]
    for i in range(len(thresholds)):
        good_low=sorted(fixed.bit_count() for fixed in range(1<<n) if not any(row["pair"][i] for (j,_),row in table.items() if j==fixed))
        good_high=sorted(fixed.bit_count() for fixed in range(1<<n) if all(row["certified"][i] for (j,_),row in table.items() if j==fixed))
        lower.append(good_low[0]); upper.append(good_high[0] if good_high else None)
    assert record["necessary_bits"]==lower and record["sufficient_bits"]==upper


def validate_pack(masks,low,steps,t,clamp2):
    assert masks and len(masks)==len(set(masks))
    assert all(0<=m<1<<len(steps) for m in masks)
    candidates=[product_corner(low,steps,m) for m in masks]
    assert all(inner(y,y)>clamp2 for y in candidates)
    assert all(incompatible(a,b,t,clamp2) for a,b in combinations(candidates,2))


def check_stress(row,low,steps,thresholds,clamp2,corrupt):
    assert row["kind"]=="stress"
    for i,(masks,t) in enumerate(zip(row["packs"],thresholds,strict=True)):
        validate_pack(masks,low,steps,t,clamp2)
        assert row["arbitrary_bit_floor"][i]==(len(masks)-1).bit_length()
        if corrupt:
            rejected(lambda: validate_pack([masks[0],*masks],low,steps,t,clamp2))
            corrupt=False


def rejected(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("corrupted evidence accepted")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args=parser.parse_args()
    spec,parent=load_protocol(),load_parent()
    context=carrier(parent)
    thresholds=list(map(Q,spec["cosines"]))
    records={}
    with (args.directory/"cases.jsonl").open() as stream:
        for line in stream:
            row=json.loads(line)
            key=tuple(row[k] for k in ("layer","domain","index","scheme"))
            assert key not in records
            records[key]=row
    captured=parent_rows(spec)
    assert records.keys()==captured.keys()
    counts=Counter(); lift_control=False; missing_control=False
    for layer,words,rows,inds in inputs(ROOT):
        flat,exp=integer_units(decoded(word) for row in words for word in row)
        w=[flat[j*K:(j+1)*K] for j in range(N)]
        for domain,index,scheme,source in activation_schemes(rows,inds,parent):
            key=layer,domain,index,scheme
            case=captured[key]; row=records[key]
            scales,_=check_encoding(case,source,scheme,context)
            check_lifts(case,source,scales,context,spec["native_lifts"])
            if not lift_control and case["mask"]:
                i=case["mask"][0]; chosen,_=policy(scheme); pair=context[3][chosen[i]]
                false_table=dict(spec["native_lifts"],**{','.join(map(str,pair)):["0","1"]})
                rejected(lambda: check_lifts(case,source,scales,context,false_table))
                lift_control=True
            low,steps,unit=alternatives(w,exp,case,scales,context[3]); clamp2=(Q(spec["epsilon"])/unit)**2
            if len(steps)<=4:
                check_sparse(row,case,low,steps,thresholds,clamp2,counts["sparse"]==0)
                if not missing_control:
                    rejected(lambda: check_sparse(dict(row,fibers=row["fibers"][1:]),case,low,steps,thresholds,clamp2,False))
                    missing_control=True
                counts["fibers"]+=len(row["fibers"])
                counts["vertices"]+=row["vertices"]
                counts["sparse"]+=1
            else:
                check_stress(row,low,steps,thresholds,clamp2,counts["stress"]==0)
                counts["stress"]+=1
    assert lift_control and missing_control
    audit={"status":"complete","protocol_sha256":DIGEST,"cases":len(records),"counts":dict(counts),"controls":spec["controls"]}
    (args.directory/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit))


if __name__=="__main__":
    main()
