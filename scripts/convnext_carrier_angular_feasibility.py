"""Certify and refute angular contracts on native ambiguity vertices."""

import argparse
import hashlib
import json
from fractions import Fraction as Q
from itertools import combinations
from math import isqrt
from pathlib import Path
import zipfile

from convnext_count_conditioned_correction import activation_schemes, carrier, dot, encode, load_protocol as load_parent, policy, wire_weights
from partial_gram_contrast import N, binary, decoded, rounded_word
from probe_partial_gram_contrast import ROOT, inputs
from sana_late_format_carrier import query


PROTOCOL = ROOT / "data/convnext-carrier-angular-feasibility-20261216/protocol.json"
DIGEST = "538c1076a6af3dc4c7c4f22c7701d61db94253b9ea803606c8917a4cf47a2061"
ERROR = Q(1,1<<40)
MASS = 1<<12


def load_protocol():
    data = PROTOCOL.read_bytes()
    assert hashlib.sha256(data).hexdigest()==DIGEST
    return json.loads(data)


def parent_rows(spec):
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


def verify_lifts(source,case,spec,context):
    base,late,cells,pairs=context
    scales,raw,ideal,flags,_=encode(source,case["scheme"],context)
    mask=[i for i,v in enumerate(flags) if v]
    assert mask==case["mask"] and raw==case["code"] and ideal==case["ideal_code"]
    assert list(map(str,scales))==case["scale"]
    chosen,_=policy(case["scheme"])
    for i in mask:
        pair=pairs[chosen[i]]
        scale=scales[i//256]
        key=tuple(query(source[i]/scale,m) for m in base)
        assert cells[key]==pair
        lifts=tuple(map(Q,spec["native_lifts"][','.join(map(str,pair))]))
        for t,output in zip(lifts,pair,strict=True):
            v=t*scale; word=rounded_word(v)
            assert word%65536==0 and decoded(word)==v and 3<abs(t)<=6
            assert tuple(query(t,m) for m in base)==key and query(t,late)==output
    return scales,mask


def ambiguity(w,weight_exponent,case,scales,mask,context):
    _,_,_,pairs=context
    chosen,_=policy(case["scheme"])
    denominator=min(scales)/2
    factor=[int(scales[i//256]/denominator) for i in mask]
    columns=[[row[i]*s for row in w] for i,s in zip(mask,factor,strict=True)]
    lower=[v+sum(col[j]*(pairs[chosen[i]][0]-case["code"][i]) for i,col in zip(mask,columns,strict=True)) for j,v in enumerate(case["raw"])]
    center=[v+sum(col[j]//2 for col in columns) for j,v in enumerate(lower)]
    unit=denominator*binary(weight_exponent)
    assert str(unit)==case["unit"] and center==case["mask_center"]["candidate"]
    return lower,columns,center,unit


def corner(lower,columns,mask):
    output=lower.copy()
    while mask:
        bit=mask&-mask
        output=[a+b for a,b in zip(output,columns[bit.bit_length()-1],strict=True)]
        mask-=bit
    return output


def direction_ok(center,y,threshold,clamp2):
    a,b,p=dot(center,center),dot(y,y),dot(center,y)
    return min(a,b)>clamp2 and p>0 and p*p>=threshold**2*a*b


def separated(y,z,yy,zz,threshold,clamp2):
    p=dot(y,z)
    return min(yy,zz)>clamp2 and (p<=0 or p*p<(2*threshold**2-1)**2*yy*zz)


def dyadic_units(vertices,norms):
    assert min(norms)>0
    b=max(norms).bit_length()//2+43
    base=1<<(2*b)
    points=[]
    for y,ee in zip(vertices,norms,strict=True):
        n=isqrt(base//ee)
        assert n*n*ee<=base<(n+1)*(n+1)*ee and ee<=2**(2*b-80)
        points.append([n*v for v in y])
    return b,points


def weighted_point(points,weights):
    return [dot(weights,x) for x in zip(*points,strict=True)]


def convex_witness(points):
    weights=[MASS]+[0]*(len(points)-1)
    p=weighted_point(points,weights)
    for _ in range(64):
        length=dot(p,p)
        s=min(range(len(points)),key=lambda i:(dot(p,points[i]),i))
        d=[MASS*v-t for t,v in zip(p,points[s],strict=True)]
        d2=dot(d,d)
        if d2==0:
            break
        frac=max(Q(0),min(Q(1),-Q(dot(p,d),d2)))
        adjusted=[int(w*(1-frac)) for w in weights]
        adjusted[s]+=MASS-sum(adjusted)
        nxt=weighted_point(points,adjusted)
        if dot(nxt,nxt)>=length:
            break
        weights,p=adjusted,nxt
    return weights,p


def fiber(vertices,real_y,key,thresholds,clamp2):
    values=[vertices[i] for i in real_y]
    norms=[dot(y,y) for y in values]
    inside=min(norms)>clamp2
    mean=[sum(a) for a in zip(*values,strict=True)]
    if inside:
        b,points=dyadic_units(values,norms)
        weights,probe=convex_witness(points)
        proof=[dot(probe,probe)<(tau-ERROR)**2*(MASS<<b)**2 for tau in thresholds]
    else:
        b,weights,probe,proof=0,[],[],[False]*len(thresholds)
    ok=[all(direction_ok(mean,y,tau,clamp2) for y in values) or bool(probe) and all(direction_ok(probe,y,tau,clamp2) for y in values) for tau in thresholds]
    separated_pair=[any(separated(values[i],values[j],norms[i],norms[j],tau,clamp2) for i,j in combinations(range(len(values)),2)) for tau in thresholds]
    assert all(not good or not bad and not pair for good,bad,pair in zip(ok,proof,separated_pair,strict=True))
    return {"fixed":key[0],"revealed":key[1],"vertices":real_y,"b":b,"weights":weights,"certified":ok,"excluded":proof,"pair":separated_pair}


def solve_sparse(lower,columns,case,thresholds,clamp2):
    n=len(columns)
    vertices=[corner(lower,columns,i) for i in range(1<<n)]
    refinements=[]
    for fixed in range(1<<n):
        buckets={}
        for i in range(1<<n):
            buckets.setdefault(i&fixed,[]).append(i)
        refinements.extend(fiber(vertices,allowed,(fixed,key),thresholds,clamp2) for key,allowed in buckets.items())
    by_fixed=[[row for row in refinements if row["fixed"]==j] for j in range(1<<n)]
    lower_bits=[]; upper_bits=[]
    for i in range(len(thresholds)):
        low=[j.bit_count() for j,rows in enumerate(by_fixed) if all(not r["pair"][i] for r in rows)]
        high=[j.bit_count() for j,rows in enumerate(by_fixed) if all(r["certified"][i] for r in rows)]
        lower_bits.append(min(low)); upper_bits.append(min(high) if high else None)
    raw=case["raw"]; middle=case["mask_center"]["candidate"]
    exact=[all(direction_ok(middle,y,t,clamp2) for y in vertices) for t in thresholds]
    base=[all(direction_ok(raw,y,t,clamp2) for y in vertices) for t in thresholds]
    return {"kind":"sparse","vertices":len(vertices),"raw_all":base,"midpoint_all":exact,
            "necessary_bits":lower_bits,"sufficient_bits":upper_bits,"fibers":refinements}


def stress_set(lower,columns,center):
    A=dot(center,center)
    axial=[dot(center,col) for col in columns]
    masks={0,(1<<len(columns))-1}
    whole=(1<<len(columns))-1
    for j in range(N):
        t=sum(1<<i for i,col in enumerate(columns) if A*col[j]>=center[j]*axial[i])
        masks.update((t,t^whole))
    return [(v,corner(lower,columns,v)) for v in sorted(masks)]


def pack(graph):
    best=[]
    for initial,bits in enumerate(graph):
        taken=[initial]
        while bits:
            picks=[j for j in range(len(graph)) if (bits>>j)&1]
            index=min(picks,key=lambda j:(-(graph[j]&bits).bit_count(),j))
            taken.append(index)
            bits &= graph[index]
        if len(taken)>len(best):
            best=taken
    return best


def solve_stress(lower,columns,center,thresholds,clamp2):
    bank=[(m,y,dot(y,y)) for m,y in stress_set(lower,columns,center) if dot(y,y)>clamp2]
    nets=[[0]*len(bank) for _ in thresholds]
    for i,j in combinations(range(len(bank)),2):
        _,x,xx=bank[i]; _,y,yy=bank[j]
        u=dot(x,y)
        for tau,graph in zip(thresholds,nets,strict=True):
            if u<=0 or u*u<(2*tau*tau-1)**2*xx*yy:
                graph[i]|=1<<j
                graph[j]|=1<<i
    packs=[[bank[i][0] for i in pack(graph)] for graph in nets]
    return {"kind":"stress","candidate_corners":len(bank),"packs":packs,
            "arbitrary_bit_floor":[(len(p)-1).bit_length() if p else 0 for p in packs]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    spec=load_protocol(); parent=load_parent(); context=carrier(parent)
    assert spec["scalar_archive"]==parent["scalar_archive"]
    thresholds=list(map(Q,spec["cosines"]))
    captured=parent_rows(spec)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"cases.jsonl").open("w") as stream:
        for layer,words,rows,indices in inputs(ROOT):
            w,exp=wire_weights(words)
            for domain,index,scheme,source in activation_schemes(rows,indices,parent):
                case=captured[layer,domain,index,scheme]
                scales,mask=verify_lifts(source,case,spec,context)
                lower,columns,center,unit=ambiguity(w,exp,case,scales,mask,context)
                clamp2=(Q(spec["epsilon"])/unit)**2
                result=solve_sparse(lower,columns,case,thresholds,clamp2) if len(mask)<=4 else solve_stress(lower,columns,center,thresholds,clamp2)
                result.update(layer=layer,domain=domain,index=index,scheme=scheme)
                stream.write(json.dumps(result,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
