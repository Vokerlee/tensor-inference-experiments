"""Compare exact-mask and count-only correction on frozen ConvNeXt banks."""

import argparse
import bisect
import hashlib
from fractions import Fraction as Q
from itertools import product
import json
import re
from pathlib import Path
import zipfile

from partial_gram_contrast import K, N, binary, decoded, integer_units
from probe_partial_gram_contrast import BASE, inputs
from sana_late_format_carrier import grid, load_protocol as load_carrier, query
from sana_preparation_cut import block_step


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/convnext-count-conditioned-correction-20261216/protocol.json"
DIGEST = "1499d7841bc5899f627b952573f9d667ec19941f05ab1a9afaf44a6d816f3025"
EPS = Q(1,1<<16)


def load_protocol():
    raw = PROTOCOL.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==DIGEST
    protocol = json.loads(raw)
    assert str(BASE)==protocol["captured_archive"]
    return protocol


def carrier(spec):
    path = ROOT/spec["scalar_archive"]
    assert path.stat().st_size < 8*1024**2
    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec["scalar_sha256"]
    with zipfile.ZipFile(path) as archive:
        raw = json.loads(archive.read("scalar.json"))
    assert raw["total_mixed"]==33 and raw["exact_base"]==29
    tables = load_carrier()["menus"]
    base = [grid(tables["e2m1"],p) for p in tables["e2m1_exponents"]] + [grid(tables["int4"],p) for p in tables["int4_exact_exponents"]]
    late = grid(tables["int4"],tables["int4_late_exponent"])
    classes = {tuple(map(Q,k)):tuple(map(int,v)) for k,v in raw["classes"]}
    return base,late,classes,[tuple(p) for p in raw["pairs"]]


def policy(name):
    if name.startswith("pair"):
        index = int(name[-1])
        return [index]*K,[1]*K
    signs = [1 if name=="cycle-lower" or (i//4)%2==0 else -1 for i in range(K)]
    return [i%4 for i in range(K)],signs


def activation_schemes(rows,indices,spec):
    for (row,index),name in product(zip(rows,indices,strict=True),spec["schemes"]):
        yield "captured",index,name,tuple(map(decoded,row))
    for label in spec["stress"]:
        values = []
        for start,end,scale in ((0,256,Q(1)),(256,K,Q(1,2))):
            for i in range(start,end):
                if i==end-1:
                    value=Q(6)
                elif label=="dense" or i%4==0:
                    value=Q(17 if (i//4)%2==0 else 19,4)
                else:
                    value=Q(0)
                values.append(value*scale)
        yield label,None,"pair2",tuple(values)


def encode(source,name,context):
    base,late,classes,pairs = context
    indices,signs = policy(name)
    raw,ideal,flags = [],[],[]
    scales = [block_step(max(map(abs,source[start:end])),1,Q(6)) for start,end in ((0,256),(256,K))]
    for i,x in enumerate(source):
        normalized = x/scales[i//256]
        key = tuple(query(normalized,m) for m in base)
        truth = int(query(normalized,late))
        pair = pairs[indices[i]]
        ambiguous = classes[key]==pair
        code = pair[0 if signs[i]==1 else 1] if ambiguous else truth
        assert truth==code or ambiguous and truth-code==signs[i]
        raw.append(code); ideal.append(truth); flags.append(ambiguous)
    return scales,raw,ideal,flags,signs


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def wire_weights(words):
    flattened,exponent=integer_units(decoded(word) for row in words for word in row)
    return [flattened[i:i+K] for i in range(0,len(flattened),K)],exponent


def outputs(w,scales,raw,ideal,flags,signs):
    unit = min(scales)
    factors = [2*int(scales[i//256]/unit) for i in range(K)]
    left = [e*s for e,s in zip(raw,factors,strict=True)]
    right = [e*s for e,s in zip(ideal,factors,strict=True)]
    error = [factor*sign if ambiguous else 0 for factor,sign,ambiguous in zip(factors,signs,flags,strict=True)]
    z = [dot(row,left) for row in w]
    ref = [dot(row,right) for row in w]
    interval = []
    for row in w:
        candidates = [v*a for v,a in zip(row,error,strict=True) if a]
        interval.append((sum(x for x in candidates if x < 0), sum(x for x in candidates if x > 0)))
    return z,ref,interval,unit/2


def telemetry(size,signs,flags):
    groups = []
    for begin,end in ((0,256),(256,K)):
        for offset in range(begin,end,size):
            for s in (-1,1):
                cols = [i for i in range(offset,min(offset+size,end)) if signs[i]==s]
                if cols:
                    count = sum(flags[i] for i in cols)
                    groups.append((offset//256,s,cols,count))
    return groups


def knots(n):
    return sorted({n,*(1<<i for i in range(n.bit_length()) if 1<<i <= n)})


def grouped(w,scales,size,signs,flags):
    groups = telemetry(size,signs,flags)
    active = [(panel,s,cols,k,knots(len(cols))) for panel,s,cols,k in groups if k]
    certificate = {mode:[] for mode in ('max','dyadic','exact')}
    factor = [2*int(s/min(scales)) for s in scales]
    for row in w:
        exact = [0,0]; dyadic = [0,0]; pooled = [0,0]
        for panel,s,cols,k,menu in active:
            entries = sorted(row[i]*s for i in cols)
            cap = menu[bisect.bisect_left(menu,k)]
            p = factor[panel]
            for d,tail in enumerate(([-v for v in entries],list(reversed(entries)))):
                pooled[d] += p*k*max(0,tail[0])
                exact[d] += p*sum(max(0,v) for v in tail[:k])
                dyadic[d] += p*sum(max(0,v) for v in tail[:cap])
        for name,(neg,pos) in zip(certificate,(pooled,dyadic,exact),strict=True):
            certificate[name].append((-neg,pos))
    entries = {'max':2*N*len(groups),'dyadic':2*N*sum(len(knots(len(cols))) for _,_,cols,_ in groups),'exact':2*N*sum(len(cols) for _,_,cols,_ in groups)}
    cost = {'groups':len(groups),'active_groups':len(active),'per_output_table_reads':2*len(active),
            'fp32_auxiliary_bytes':{name:4*value for name,value in entries.items()},'entries':entries,
            'count_checks':K,'correction_shift_adds':2*N*len(active),'max_mode_count_products':2*N*len(active)}
    return certificate,cost


def certify(raw,ideal,interval,unit,taus,centered):
    for x,y,(lo,hi) in zip(raw,ideal,interval,strict=True):
        assert lo<=y-x<=hi and not (lo%2 or hi%2)
    if centered:
        candidate = [x+(a+b)//2 for x,(a,b) in zip(raw,interval,strict=True)]
        width = [(b-a)//2 for a,b in interval]
    else:
        candidate = raw
        width = [max(-a,b) for a,b in interval]
    A,B = dot(candidate,candidate),dot(width,width)
    eps2 = (EPS/unit)**2
    d = A-B-eps2
    branch = d>0 and d*d>4*B*eps2
    U,V = dot(candidate,ideal),dot(ideal,ideal)
    actual = [A>eps2 and V>eps2 and U>0 and U*U>=tau*tau*A*V for tau in taus]
    guard = [branch and B<=(1-tau*tau)*A for tau in taus]
    assert all(not g or a for g,a in zip(guard,actual,strict=True))
    return {"delta":[list(row) for row in interval],"candidate":candidate,"radius_squared":B,"clamp":branch,"certified":guard,"actual":actual}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    spec=load_protocol(); context=carrier(spec); taus = list(map(Q,re.findall(r"\d+/\d+",spec["receiver"])))
    assert len(taus) == 5
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"cases.jsonl").open("w") as stream:
        for layer,words,rows,indices in inputs(ROOT):
            w,exponent=wire_weights(words)
            for domain,index,scheme,source in activation_schemes(rows,indices,spec):
                scales,code,ideal,flags,signs=encode(source,scheme,context)
                raw,exact,interval,unit=outputs(w,scales,code,ideal,flags,signs)
                unit *= binary(exponent)
                result={"layer":layer,"domain":domain,"index":index,"scheme":scheme,"scale":list(map(str,scales)),"code":code,"ideal_code":ideal,"mask":[i for i,v in enumerate(flags) if v],
                        "unit":str(unit),"raw":raw,"ideal":exact,"raw_guard":certify(raw,exact,interval,unit,taus,False),
                        "mask_center":certify(raw,exact,interval,unit,taus,True),"grouped":[],
                        "cost":{"active_columns":sum(flags),"per_output_column_reads":sum(flags),"column_fp32_auxiliary_bytes":4*N*K,"shift_adds":N*sum(flags)}}
                for size in spec["physical_group_sizes"]:
                    intervals,cost=grouped(w,scales,size,signs,flags)
                    for v in intervals.values():
                        assert all(a<=c<=d<=b for (a,b),(c,d) in zip(v,interval,strict=True))
                    result["grouped"].append({"size":size,"cost":cost,"modes":{key:certify(raw,exact,bounds,unit,taus,True) for key,bounds in intervals.items()}})
                stream.write(json.dumps(result,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
