"""Audit centered receiver arithmetic, Euclidean certificates, and radial controls."""

import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
import json
from math import isqrt
from pathlib import Path

from convnext_carrier_angular_feasibility import ambiguity, corner, load_protocol as load_angular, parent_rows, stress_set, verify_lifts
from convnext_centered_normalization import DIGEST, ERR, MASS, STEP, load_parent, load_protocol
from convnext_count_conditioned_correction import activation_schemes, carrier, load_protocol as load_count, wire_weights
from probe_partial_gram_contrast import ROOT, inputs


def distance2(a,b):
    return sum((x-y)**2 for x,y in zip(a,b,strict=True))


def receiver(source,unit,mode):
    out=[]
    d=mode["group"]
    for i in range(0,len(source),d):
        values=[x*unit for x in source[i:i+d]]
        mean=sum(values)/d if mode["center"] else 0
        z=[x-mean for x in values]
        v=sum(x*x for x in z)+d*Q(mode["epsilon"])
        for x in z:
            y=(x*STEP)**2/v
            n=isqrt(y.numerator//y.denominator)
            assert n*n<=y<(n+1)**2
            out.append(n if x>=0 else -n)
    return out


def floorroot(x):
    r=Q(x)
    return isqrt(r.numerator//r.denominator)


def check_upper(values,center,scale,pad,groups,limits):
    distances=[distance2([scale*x for x in row],center) for row in values]
    result=[]
    for limit in limits:
        length=floorroot(groups*(limit*STEP*scale)**2)-pad
        result.append(length>=0 and all(d<=length*length for d in distances))
    return result


def check_sparse(output,refs,raw,mid,unit,mode,limits):
    points=[receiver(r,unit,mode) for r in refs]
    groups=len(refs[0])//mode["group"]
    assert output["name"]==mode["name"]
    assert output["raw"]==check_upper(points,receiver(raw,unit,mode),1,2*ERR,groups,limits)
    assert output["midpoint"]==check_upper(points,receiver(mid,unit,mode),1,2*ERR,groups,limits)
    w=output["weights"]
    assert len(w)==len(points) and min(w)>=0 and sum(w)==MASS
    center=[sum(a*b for a,b in zip(w,column,strict=True)) for column in zip(*points,strict=True)]
    assert output["possible"]==check_upper(points,center,MASS,ERR*MASS,groups,limits)
    pairs=[(i,j,distance2(points[i],points[j])) for i,j in combinations(range(len(points)),2)]
    var=sum(w[i]*w[j]*v for i,j,v in pairs)
    max_pair=max((v for _,_,v in pairs),default=0)
    assert output["pair_excluded"]==[isqrt(max_pair)>2*ERR+floorroot(groups*(2*t*STEP)**2) for t in limits]
    assert output["variance_excluded"]==[isqrt(var)>ERR*MASS+floorroot(groups*(t*STEP*MASS)**2) for t in limits]


def check_pack(pack,mode,references,limit):
    assert pack and len(pack)==len(set(pack)) and set(pack)<=references.keys()
    points=[references[i] for i in pack]
    groups=len(points[0])//mode["group"]
    expected=2*ERR+floorroot(groups*(2*limit*STEP)**2)
    assert all(isqrt(distance2(a,b))>expected for a,b in combinations(points,2))


def check_radial(records):
    scale=(Q(1,8),Q(1,27),Q(1),Q(8),Q(27))
    for row,a in zip(records,scale,strict=True):
        assert Q(row["a"])==a
        u=Q(row["peak_squared"])
        # When a is a rational cube, recover its squared cube root from the frozen menu.
        s={Q(1,8):Q(1,4),Q(1,27):Q(1,9),Q(1):Q(1),Q(8):Q(4),Q(27):Q(9)}[a]
        assert s**3==a*a and u*s*(s+1)==1
        g=Q(row["gap_squared"])
        assert g*(1+s+s*s)==(s-1)**2
        for k,entry in zip((Q(1,2),Q(1),Q(2)),row["checks"],strict=True):
            value,admitted,attains=entry
            v=Q(value)
            p=1+1/v; q=1+1/(a*a*v)
            signed=1/p+1/q-g
            condition=signed<=0 or signed*signed*p*q<=4
            equality=signed>=0 and signed*signed*p*q==4
            assert v==k*u and admitted==condition and attains==equality
    for d in (8,32,96):
        values=[i-d//3 for i in range(d)]
        shifted=[v+17 for v in values]
        for epsilon in ("1/65536","1/256"):
            m={"group":d,"center":True,"epsilon":epsilon}
            assert receiver(values,Q(1),m)==receiver(shifted,Q(1),m)
            m["center"]=False
            assert receiver(values,Q(1),m)!=receiver(shifted,Q(1),m)


def reject(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("corrupted evidence was accepted")


def check_names(modes,expected):
    assert [row["name"] for row in modes]==[row["name"] for row in expected]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args=parser.parse_args()
    spec=load_protocol(); angular=load_angular(); parent=load_count(); context=carrier(parent)
    limits=list(map(Q,spec["rms_limits"]))
    radial=json.loads((args.directory/"radial.json").read_text())
    check_radial(radial)
    reject(lambda: check_radial([dict(radial[0],gap_squared="9"),*radial[1:]]))
    rows={}
    with (args.directory/"cases.jsonl").open() as stream:
        for line in stream:
            row=json.loads(line); key=tuple(row[k] for k in ("layer","domain","index","scheme"))
            assert key not in rows
            rows[key]=row
    families=load_parent(spec); records=parent_rows(angular)
    assert rows.keys()==families.keys()==records.keys()
    tally=Counter()
    for layer,words,activations,indices in inputs(ROOT):
        w,exp=wire_weights(words)
        for domain,index,scheme,source in activation_schemes(activations,indices,parent):
            key=layer,domain,index,scheme
            case=records[key]; row=rows[key]
            scales,mask=verify_lifts(source,case,angular,context)
            low,steps,mid,unit=ambiguity(w,exp,case,scales,mask,context)
            check_names(row["variants"],spec["receivers"])
            if not tally["sparse"]:
                reject(lambda: check_names(row["variants"][:-1],spec["receivers"]))
            if domain=="captured":
                refs=[corner(low,steps,i) for i in range(1<<len(mask))]
                assert len(refs)==row["refs"]==families[key]["vertices"]
                for data,mode in zip(row["variants"],spec["receivers"],strict=True):
                    check_sparse(data,refs,case["raw"],mid,unit,mode,limits)
                    if not tally["sparse"]:
                        bad=dict(data,possible=[not data["possible"][0],*data["possible"][1:]])
                        reject(lambda: check_sparse(bad,refs,case["raw"],mid,unit,mode,limits))
                tally["sparse"]+=1
            else:
                clamp2=(Q(angular["epsilon"])/unit)**2
                refs={i:v for i,v in stress_set(low,steps,mid) if sum(a*a for a in v)>clamp2}
                assert len(refs)==row["refs"]==families[key]["candidate_corners"]
                for data,mode in zip(row["variants"],spec["receivers"],strict=True):
                    observed={v for p in data["packs"] for v in p}
                    projected={v:receiver(refs[v],unit,mode) for v in observed}
                    for i,(p,t) in enumerate(zip(data["packs"],limits,strict=True)):
                        check_pack(p,mode,projected,t)
                        assert data["bit_floor"][i]==(len(p)-1).bit_length()
                        if not tally["stress"]:
                            reject(lambda: check_pack([*p,p[0]],mode,projected,t))
                tally["stress"]+=1
    audit={"status":"complete","protocol_sha256":DIGEST,"cases":len(rows),"populations":dict(tally),"receivers":len(spec["receivers"]),"radial":len(radial),"controls":spec["controls"]}
    (args.directory/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit))


if __name__=="__main__":
    main()
