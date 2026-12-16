"""Evaluate centered-normalization continuations on legal late-carrier vertices."""

import argparse
import hashlib
import json
from fractions import Fraction as Q
from itertools import combinations
from math import isqrt
from pathlib import Path
import zipfile

from convnext_carrier_angular_feasibility import ambiguity, corner, load_protocol as load_angular, pack, parent_rows, stress_set, verify_lifts
from convnext_count_conditioned_correction import activation_schemes, carrier, load_protocol as load_count, wire_weights
from probe_partial_gram_contrast import ROOT, inputs


PROTOCOL = ROOT / "data/convnext-centered-normalization-feasibility-20261216/protocol.json"
DIGEST = "5e89df3906457d557a120957baa748268cfe42e61545ecb10163f8a300498cb6"
STEP = 1<<48
ERR = 16
MASS = 1<<12


def load_protocol():
    data=PROTOCOL.read_bytes()
    assert hashlib.sha256(data).hexdigest()==DIGEST
    return json.loads(data)


def load_parent(spec):
    path=ROOT/spec["parent_archive"]
    assert path.stat().st_size<8*1024**2
    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec["parent_sha256"]
    with zipfile.ZipFile(path) as archive:
        item=archive.getinfo("cases.jsonl")
        assert item.file_size<8*1024**2
        payload=[json.loads(line) for line in archive.read(item).splitlines()]
    result={tuple(row[k] for k in ("layer","domain","index","scheme")):row for row in payload}
    assert len(result)==len(payload)
    return result


def square(x):
    return sum(v*v for v in x)


def distance2(a,b):
    return sum((x-y)**2 for x,y in zip(a,b,strict=True))


def normalization(y,unit,mode):
    size=mode["group"]
    epsilon=Q(mode["epsilon"])/unit**2
    output=[]
    for i in range(0,len(y),size):
        group=y[i:i+size]
        if mode["center"]:
            total=sum(group)
            z=[size*v-total for v in group]
            extra=epsilon*size**3
        else:
            z=group
            extra=epsilon*size
        denominator=square(z)+extra
        for v in z:
            mag=isqrt(v*v*STEP**2*denominator.denominator//denominator.numerator)
            output.append(-mag if v < 0 else mag)
    return output


def box_upper(center,vertices,pad,factor,group_count,limits):
    top=max(distance2(center,[factor*v for v in values]) for values in vertices)
    root=isqrt(top); up=root+int(root*root!=top)
    return [(up+pad)**2<=group_count*(STEP*factor*limit)**2 for limit in limits]


def excluded_pair(d2,factor,group_count,limit):
    gap=isqrt(d2)-2*ERR*factor
    return gap>0 and gap**2>group_count*(2*STEP*factor*limit)**2


def mean_image(points,weights):
    return [sum(a*b for a,b in zip(weights,row,strict=True)) for row in zip(*points,strict=True)]


def euclidean_ball(points):
    weights=[MASS]+[0]*(len(points)-1)
    u=mean_image(points,weights)
    norms=list(map(square,points))
    var_n=0
    for _ in range(64):
        dist=[distance2(u,[MASS*v for v in p]) for p in points]
        i=max(range(len(points)),key=dist.__getitem__)
        longest=dist[i]
        if not longest:
            break
        t=Q(longest-var_n,2*longest)
        provisional=[int(w*(1-t)) for w in weights]
        provisional[i]+=MASS-sum(provisional)
        new=mean_image(points,provisional)
        objective=MASS*sum(w*n for w,n in zip(provisional,norms,strict=True))-square(new)
        if objective<=var_n:
            break
        u,weights,var_n=new,provisional,objective
    return weights,u,var_n


def sparse_result(low,steps,raw,mid,unit,mode,limits):
    vertices=[normalization(corner(low,steps,v),unit,mode) for v in range(1<<len(steps))]
    group_count=len(raw)//mode["group"]
    decoded=normalization(raw,unit,mode)
    corrected=normalization(mid,unit,mode)
    weights,center,var=euclidean_ball(vertices)
    farthest=max((distance2(x,y) for x,y in combinations(vertices,2)),default=0)
    return {"name":mode["name"],"raw":box_upper(decoded,vertices,2*ERR,1,group_count,limits),
            "midpoint":box_upper(corrected,vertices,2*ERR,1,group_count,limits),
            "weights":weights,"possible":box_upper(center,vertices,ERR*MASS,MASS,group_count,limits),
            "pair_excluded":[excluded_pair(farthest,1,group_count,t) for t in limits],
            "variance_excluded":[isqrt(var)>ERR*MASS and (isqrt(var)-ERR*MASS)**2>group_count*(STEP*MASS*t)**2 for t in limits]}


def stress_result(bank,unit,mode,limits):
    images=[normalization(y,unit,mode) for _,y in bank]
    nets=[[0]*len(bank) for _ in limits]
    group_count=len(images[0])//mode["group"]
    for i,j in combinations(range(len(bank)),2):
        length=distance2(images[i],images[j])
        for t,graph in zip(limits,nets,strict=True):
            if excluded_pair(length,1,group_count,t):
                graph[i]|=1<<j
                graph[j]|=1<<i
    packs=[[bank[i][0] for i in pack(graph)] for graph in nets]
    return {"name":mode["name"],"packs":packs,"bit_floor":[(len(p)-1).bit_length() if p else 0 for p in packs]}


def radial_controls():
    results=[]
    for reciprocal in (Q(1,2),Q(1,3),Q(1),Q(2),Q(3)):
        s=reciprocal**2
        a=s*reciprocal
        peak=1/(s*(s+1))
        bound=(s-1)**2/(s*s+s+1)
        checks=[]
        for factor in (Q(1,2),Q(1),Q(2)):
            T=peak*factor
            p=T/(1+T); q=a*a*T/(1+a*a*T)
            z=p+q-bound
            exact=z>=0 and z*z==4*p*q
            safe=z<=0 or z*z<=4*p*q
            assert safe and (exact or factor!=1)
            checks.append([str(T),safe,exact])
        results.append({"a":str(a),"peak_squared":str(peak),"gap_squared":str(bound),"checks":checks})
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    spec=load_protocol(); angular=load_angular(); parent=load_count(); context=carrier(parent)
    families=load_parent(spec); records=parent_rows(angular)
    limits=list(map(Q,spec["rms_limits"]))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"radial.json").write_text(json.dumps(radial_controls(),indent=2)+"\n")
    with (args.output/"cases.jsonl").open("w") as stream:
        for layer,words,rows,indices in inputs(ROOT):
            w,exp=wire_weights(words)
            for domain,index,scheme,source in activation_schemes(rows,indices,parent):
                key=layer,domain,index,scheme
                case=records[key]
                scales,mask=verify_lifts(source,case,angular,context)
                low,steps,mid,unit=ambiguity(w,exp,case,scales,mask,context)
                if domain=="captured":
                    assert families[key]["vertices"]==1<<len(steps)
                    variants=[sparse_result(low,steps,case["raw"],mid,unit,mode,limits) for mode in spec["receivers"]]
                    count=1<<len(steps)
                else:
                    clamp2=(Q(angular["epsilon"])/unit)**2
                    bank=[(v,y) for v,y in stress_set(low,steps,mid) if square(y)>clamp2]
                    count=len(bank)
                    assert count==families[key]["candidate_corners"]
                    variants=[stress_result(bank,unit,mode,limits) for mode in spec["receivers"]]
                stream.write(json.dumps({"layer":layer,"domain":domain,"index":index,"scheme":scheme,"refs":count,"variants":variants},separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
