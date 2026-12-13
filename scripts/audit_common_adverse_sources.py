"""Independent interval-grid audit of simultaneous adverse-source claims."""

import argparse
from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FILES = ("scripts/adaptive_adverse_sources.py", "scripts/probe_common_adverse_sources.py",
         "scripts/audit_common_adverse_sources.py", "tests/test_common_adverse_sources.py",
         ".github/workflows/common-adverse-source.yml", "scripts/research_log_capsule.py")
BOXES = (
    ("fixed-values", ((F(1,2),F(1,2)),(F(7,8),F(7,8)),(F(64),F(64)))),
    ("mixed-widths", ((F(1,2),F(1,2)),(F(5,8),F(9,8)),(F(64),F(64)))),
    ("signed", ((-F(9,8),-F(5,8)),(-F(1,2),F(1,2)),(F(63),F(65)))),
    ("all-small", ((-F(1,8),F(1,8)),(F(0),F(1,4)),(F(1,8),F(3,8)))),
    ("separated", ((F(6),F(13,2)),(F(7),F(113,16)),(F(127,2),F(129,2)))),
    ("threshold-crossings", ((F(13,2),F(15,2)),(F(125,2),F(129,2)),(F(127),F(128)))),
    ("unequal-radii", ((F(7),F(7)),(F(6),F(7)),(F(0),F(1,16)))),
    ("scale-spread", ((F(0),F(0)),(F(1,128),F(3,128)),(F(63),F(65)))),
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def fraction(pair):
    need(len(pair)==2 and all(type(x) is int for x in pair) and pair[1]>0,"invalid fraction")
    result=F(*pair)
    need([result.numerator,result.denominator]==pair,"noncanonical fraction")
    return result


def encode(value):
    if isinstance(value,F):
        return [value.numerator,value.denominator]
    if isinstance(value,dict):
        return {key:encode(item) for key,item in value.items()}
    if isinstance(value,(tuple,list)):
        return [encode(item) for item in value]
    return value


@lru_cache(maxsize=1024)
def power(exponent):
    return F(2)**exponent


def ceiling(number):
    need(number>0,"positive ratio required")
    exponent=number.numerator.bit_length()-number.denominator.bit_length()
    while power(exponent)<number:
        exponent+=1
    while power(exponent-1)>=number:
        exponent-=1
    return exponent


def direct(values,positive,negative=None):
    negative=positive if negative is None else negative
    ratio=max(max(F(0),x/positive,-x/negative) for x in values)
    exponent=ceiling(ratio) if ratio else None
    step=power(exponent) if exponent is not None else F(1)
    codes=[]
    for x in values:
        lower=x//step
        a,b=abs(x-lower*step),abs(x-(lower+1)*step)
        k=lower if a<b or (a==b and lower%2==0) else lower+1
        need(-negative<=k<=positive,"independent code outside range")
        codes.append(k)
    error=max(abs(x-k*step) for x,k in zip(values,codes,strict=True))
    return dict(exponent=exponent,codes=codes,error=error)


@lru_cache(maxsize=4096)
def extrema(low,high,exponent,first,last):
    """Finite centers, midpoints, endpoints; no envelope or adversary theorem."""
    need(low<=high,"empty grid interval")
    step=power(exponent)
    centers=[(k,k*step) for k in range(first,last+1)]
    candidates=[]
    for name,x in (("low",low),("high",high)):
        distance,index=min((abs(x-y),k) for k,y in centers)
        candidates.append((distance,x,name,index))
    for k,x in centers:
        if low<=x<=high:
            candidates.append((F(0),x,"center",k))
        if k<last and low<=x+step/2<=high:
            candidates.append((step/2,x+step/2,"midpoint",k))
    smallest=min(candidates,key=lambda x:x[0])
    largest=max(candidates,key=lambda x:x[0])
    return dict(infimum=smallest[0],supremum=largest[0],argmin=smallest[1:],argmax=largest[1:])


def scale_bounds(intervals,positive,negative):
    lower=max(max(F(0),low/positive,-high/negative) for low,high in intervals)
    upper=max(max(F(0),high/positive,-low/negative) for low,high in intervals)
    return lower,upper


@lru_cache(maxsize=512)
def oracle(intervals,positive,negative=None):
    negative=positive if negative is None else negative
    low_ratio,high_ratio=scale_bounds(intervals,positive,negative)
    if not high_ratio:
        return dict(intervals=intervals,positive=positive,negative=negative,infimum=F(0),supremum=F(0),scales=[],tail=None)
    upper=ceiling(high_ratio)
    lower=ceiling(low_ratio) if low_ratio else upper-10
    scales=[]
    infima,suprema=[],[]
    for exponent in range(lower,upper+1):
        step=power(exponent)
        base=[(max(low,-negative*step),min(high,positive*step)) for low,high in intervals]
        need(all(low<=high for low,high in base),"scale bounds admitted an empty clipped interval")
        basic=[extrema(low,high,exponent,-negative,positive) for low,high in base]
        branches=[]
        for i,(lo,hi) in enumerate(base):
            for sign in (-1,1):
                threshold=(positive if sign==1 else negative)*step/2
                low=max(lo,threshold) if sign==1 else lo
                high=min(hi,-threshold) if sign==-1 else hi
                lo_open=sign==1 and lo<=threshold
                hi_open=sign==-1 and hi>=-threshold
                nonempty=low<high or (low==high and not lo_open and not hi_open)
                branch=dict(anchor=i,sign=sign,threshold=threshold,
                            interval=(low,high,lo_open,hi_open),nonempty=nonempty)
                if nonempty:
                    changed=extrema(low,high,exponent,-negative,positive)
                    items=[changed if j==i else item for j,item in enumerate(basic)]
                    infimum=max(x["infimum"] for x in items)
                    supremum=max(x["supremum"] for x in items)
                    branch.update(changed=changed,infimum=infimum,supremum=supremum)
                    infima.append(infimum)
                    suprema.append(supremum)
                branches.append(branch)
        scales.append(dict(exponent=exponent,base=base,extrema=basic,branches=branches))
    need(suprema,"no actual covering-scale rectangle")
    supremum=max(suprema)
    tail=None
    if not low_ratio:
        bound=power(lower-2)
        need(bound<=supremum,"omitted finer-scale tail is not dominated")
        tail=dict(last_omitted_exponent=lower-1,halfstep_bound=bound,dominated=True)
    return dict(intervals=intervals,positive=positive,negative=negative,
                infimum=min(infima) if low_ratio else F(0),supremum=supremum,scales=scales,tail=tail)


def check_coordinate(interval,epsilon,row):
    low,high=interval
    need(row["interval"]==encode(interval),"coordinate binding mismatch")
    u=fraction(row["selected"])
    magnitude=fraction(row["selected_magnitude"])
    need(low<=u<=high and abs(u)==magnitude,"representative outside interval")
    first=F(0) if low<=0<=high else min(abs(low),abs(high))
    last=max(abs(low),abs(high))
    need(row["magnitude"]==encode((first,last)),"magnitude interval mismatch")
    scalar=[]
    if last<=epsilon:
        need(row["first_failure"] is None and row["levels"]==[] and row["obligations"]==[]
             and row["rightmost_band"] is None,"harmless coordinate misclassified")
        return scalar
    b=ceiling(2*epsilon)
    if power(b-1)<=epsilon:
        b+=1
    while True:
        step=power(b)
        result=extrema(first,last,b,first//step,last//step+1)
        scalar.append(dict(exponent=b,analysis=result))
        if result["supremum"]>epsilon:
            break
        b+=1
    need(row["first_failure"]==b,"wrong first-failure exponent")
    need([level["exponent"] for level in row["levels"]]==[r["exponent"] for r in scalar],"missing scalar level")
    step=power(b)
    need(abs(magnitude-round(magnitude/step)*step)>epsilon,"representative misses its first failure")
    # Validate the band inventory from level-set boundaries, independently of construction.
    for level in row["levels"]:
        s=power(level["exponent"])
        expected=[]
        if s>2*epsilon:
            for k in range(first//s,last//s+1):
                lo,hi=max(first,k*s+epsilon),min(last,(k+1)*s-epsilon)
                opened=(lo==k*s+epsilon,hi==(k+1)*s-epsilon)
                if lo<hi or (lo==hi and not any(opened)):
                    expected.append(dict(index=k,low=lo,high=hi,low_open=opened[0],high_open=opened[1]))
        need(level["bands"]==encode(expected),"failing-band inventory mismatch")
    need(row["rightmost_band"]==row["levels"][-1]["bands"][-1],"not the rightmost band")
    band=row["rightmost_band"]
    need(fraction(band["low"])<=magnitude<=fraction(band["high"]),"representative outside failing band")
    expected=[]
    for q in (1,7,127):
        a=b
        while q*power(a-1)<last:
            threshold=q*power(a-1)
            route="anchor" if fraction(band["high"])>threshold else "self-failure"
            bound=threshold if route=="anchor" else q*power(b-1)
            need(magnitude>bound,"strict threshold obligation failed")
            expected.append(dict(q=q,exponent=a,threshold=threshold,route=route,required=bound))
            a+=1
    need(row["obligations"]==encode(expected),"threshold obligation inventory mismatch")
    return scalar


def check_actual(values,positive,negative,data):
    expected=direct(values,positive,negative)
    need(data==encode(expected),"actual scale/code/error mismatch")
    return expected["error"]


def tilings(options,start=0):
    if start==len(options):
        return [()]
    return [((start,length,q),)+tail for length,q in options[start] for tail in tilings(options,start+length)]


def priced(plans,flags,prices):
    return [dict(actions=p,cost=sum(prices[q] for _,_,q in p),eligible=all(not q or flags[start,length,q]
            for start,length,q in p)) for p in plans]


def optimum(rows):
    return min(r["cost"] for r in rows if r["eligible"])


def check_arrangement(row,signed):
    cuts=(F(509,8),F(255,4),F(64),F(513,8)) if signed else (F(5,8),F(3,4),F(1),F(9,8))
    need(row["cuts"]==encode(cuts) and fraction(row["epsilon"])==F(1,4)
         and row["kind"]==("signed-int8" if signed else "even-q"),"negative arrangement changed")
    # Enumerate ALL covering, rounding and tolerance boundaries for the variable.
    critical={cuts[0],cuts[-1]}
    definitions=((127,128),(127,128)) if signed else ((2,2),(127,127))
    full=((F(1,2),F(1,2)),(-cuts[-1],-cuts[0]) if signed else (cuts[0],cuts[-1]),(F(64),F(64)))
    evidence=[]
    for action,(qp,qm) in enumerate(definitions):
        intervals=full[:2] if action==0 else full[1:]
        lr,hr=scale_bounds(intervals,qp,qm)
        for a in range(ceiling(lr),ceiling(hr)+1):
            step=power(a)
            candidates=[qp*step/2,-qm*step/2,qp*step,-qm*step]
            for k in range(-qm,qp+1):
                candidates.extend((k*step,k*step-F(1,4),k*step+F(1,4)))
                if k<qp:
                    candidates.append((k+F(1,2))*step)
            for x in candidates:
                z=-x if signed else x
                if cuts[0]<=z<=cuts[-1]:
                    critical.add(z)
    need(sorted(critical)==list(cuts),"negative arrangement omitted a numeric breakpoint")
    cells=[]
    for i,low in enumerate(cuts):
        cells.append((low,low,False,False,low))
        if i+1<len(cuts):
            cells.append((low,cuts[i+1],True,True,(low+cuts[i+1])/2))
    need(len(row["states"])==len(cells),"missing negative cell")
    flags=[]
    for index,(state,(low,high,lo_open,hi_open,z)) in enumerate(zip(row["states"],cells,strict=True)):
        need((fraction(state["low"]),fraction(state["high"]),state["low_open"],state["high_open"],fraction(state["z"]))
             ==(low,high,lo_open,hi_open,z),"negative cell binding changed")
        source=(F(1,2),-z if signed else z,F(64))
        need(state["source"]==encode(source),"negative source changed")
        mask=[]
        cellbox=((F(1,2),F(1,2)),(-high,-low) if signed else (low,high),(F(64),F(64)))
        for action,(qp,qm) in enumerate(definitions):
            values=source[:2] if action==0 else source[1:]
            error=check_actual(values,qp,qm,state["actual"][action])
            mask.append(error<=F(1,4))
            interval=cellbox[:2] if action==0 else cellbox[1:]
            evidence.append(dict(id=f"{'signed' if signed else 'even'}/{index}/{action}",
                                 open_cell=(lo_open,hi_open),analysis=oracle(interval,qp,qm)))
        need(mask==state["eligible"] and any(mask),"negative action flags/coverage failed")
        expected=[dict(actions=["A","fallback2"],cost=2,eligible=mask[0]),
                  dict(actions=["fallback0","B"],cost=2,eligible=mask[1]),
                  dict(actions=["fallback0","fallback1","fallback2"],cost=3,eligible=True)]
        need(state["plans"]==expected and state["optimum"]==2,"negative observed optimum mismatch")
        flags.append(mask)
    guaranteed=[all(f[i] for f in flags) for i in range(2)]
    need(guaranteed==row["guaranteed"]==[False,False] and not row["common_adverse"]
         and (row["actual_minimum"],row["actual_maximum"],row["guaranteed_optimum"])==(2,2,3),
         "negative resource gap mismatch")
    return evidence


def check_controls(data):
    evidence=check_arrangement(data["even"],False)+check_arrangement(data["signed"],True)
    row=data["correlated"]
    inventory=[(start,length,127) for start in range(4) for length in range(1,min(2,4-start)+1)]
    need(row["inventory"]==encode(inventory) and len(row["states"])==2,"correlated fixture changed")
    options=[[(1,0)]+[(length,127) for length in range(1,min(2,4-start)+1)] for start in range(4)]
    plans=tilings(options)
    flags=[]
    for state_index,(state,values) in enumerate(zip(row["states"],((F(64),F(64),F(64),F(1,2)),(F(64),F(1,2),F(64),F(64))),strict=True)):
        need(state["source"]==encode(values),"correlated source changed")
        mask=[]
        for item,actual in zip(inventory,state["actual"],strict=True):
            start,length,q=item
            mask.append(check_actual(values[start:start+length],q,q,actual)<=F(1,4))
            evidence.append(dict(id=f"correlated/{state_index}/{start}/{length}",
                                 analysis=oracle(tuple((x,x) for x in values[start:start+length]),q)))
        table=priced(plans,dict(zip(inventory,mask,strict=True)),{0:1,127:1})
        need(state["eligible"]==mask and state["plans"]==encode(table) and state["optimum"]==optimum(table)==3,
             "correlated actual plan mismatch")
        flags.append(mask)
    possible=[any(f[i] for f in flags) for i in range(len(inventory))]
    guaranteed=[all(f[i] for f in flags) for i in range(len(inventory))]
    pp=priced(plans,dict(zip(inventory,possible,strict=True)),{0:1,127:1})
    gp=priced(plans,dict(zip(inventory,guaranteed,strict=True)),{0:1,127:1})
    need(row["possible"]==possible and row["guaranteed"]==guaranteed
         and row["possible_plans"]==encode(pp) and row["guaranteed_plans"]==encode(gp)
         and row["possible_optimum"]==optimum(pp)==2 and row["guaranteed_optimum"]==optimum(gp)==4
         and not row["common_adverse"] and not any(f==guaranteed for f in flags),"correlated gap mismatch")
    price=data["varying_price"]
    need(price==dict(states=["u","v"],actions=["A","B"],eligible=[[True,True],[True,True]],
                     costs=[[0,1],[1,0]],worst_adaptive=0,best_fixed_worst=1),"varying-price counter changed")
    need(max(min(r) for r in price["costs"])==0 and min(max(r[i] for r in price["costs"]) for i in range(2))==1,
         "varying-price quantifiers failed")
    return evidence


def rejected(callback,label):
    try:
        callback()
    except ValueError:
        return label
    raise ValueError("corruption was accepted: "+label)


def audit(directory):
    report=json.loads((directory/"report.json").read_text())
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    need(report["status"]=="complete" and report["revision"]==revision and report["python"]=="3.12.16","producer source/version incomplete")
    need(report["sources"]=={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in FILES},"source hashes mismatch")
    need(set(report["files"])=={"representatives.json","actions.json","plans.json","controls.json"},"producer inventory changed")
    for name,metadata in report["files"].items():
        raw=(directory/name).read_bytes()
        need(metadata==dict(bytes=len(raw),sha256=sha256(raw).hexdigest()),"table hash mismatch")
    need(report["claims"]==dict(novelty=False,general_theorem_executed=False,hardware_energy=False,hardware_cycles=False,
                                neural_quality=False,finite_source_extrema=False),"scope changed")
    representatives,actions,resources,controls=[json.loads((directory/n).read_text()) for n in
        ("representatives.json","actions.json","plans.json","controls.json")]
    expected=[(f"{name}/eps{eps.numerator}-{eps.denominator}",intervals,eps) for name,intervals in BOXES for eps in (F(1,8),F(1,4))]
    need(len(representatives)==16 and len(actions)==336 and len(resources)==32,"missing positive domain")
    lookup={}
    scalar_evidence=[]
    for row,(identifier,intervals,epsilon) in zip(representatives,expected,strict=True):
        need(row["id"]==identifier and row["intervals"]==encode(intervals) and fraction(row["epsilon"])==epsilon
             and row["formats"]==[1,7,127] and len(row["coordinates"])==3,"source box binding changed")
        for i,(interval,coordinate) in enumerate(zip(intervals,row["coordinates"],strict=True)):
            scalar_evidence.append(dict(case=identifier,coordinate=i,levels=check_coordinate(interval,epsilon,coordinate)))
        source=tuple(fraction(c["selected"]) for c in row["coordinates"])
        need(row["source"]==encode(source),"global witness does not bind coordinate representatives")
        lookup[identifier]=(intervals,epsilon,source)
    inventory=[(identifier,subset,q) for identifier,_,_ in expected for length in range(1,4)
               for subset in combinations(range(3),length) for q in (1,7,127)]
    evidence=[]
    flags={}
    for row,(identifier,subset,q) in zip(actions,inventory,strict=True):
        need((row["case"],row["subset"],row["q"])==(identifier,list(subset),q),"action binding changed")
        intervals,epsilon,source=lookup[identifier]
        analysis=oracle(tuple(intervals[i] for i in subset),q)
        actual=check_actual(tuple(source[i] for i in subset),q,q,row["actual"])
        universal=analysis["supremum"]<=epsilon
        need(type(row["proposed_universal"]) is bool and row["proposed_universal"]==universal,
             "false universal action flag")
        need((actual<=epsilon)==universal,"single source does not realize the entire guaranteed mask")
        flags[identifier,subset,q]=universal
        evidence.append(dict(case=identifier,subset=subset,q=q,analysis=analysis))
    total_plans=0
    for number,row in enumerate(resources):
        identifier,_,_=expected[number//2]
        schedule="unit" if number%2==0 else "unequal"
        prices={0:1,1:1,7:1,127:1} if schedule=="unit" else {0:5,1:1,7:2,127:4}
        need(row["case"]==identifier and row["schedule"]==schedule and row["prices"]=={str(k):v for k,v in prices.items()},
             "fixed-price case changed")
        options=[[(1,0)]+[(length,q) for length in range(1,4-start) for q in (1,7,127)] for start in range(3)]
        mapping={(start,length,q):flags[identifier,tuple(range(start,start+length)),q]
                 for start in range(3) for length in range(1,4-start) for q in (1,7,127)}
        table=priced(tilings(options),mapping,prices)
        need(row["plans"]==encode(table) and row["universal_optimum"]==row["source_optimum"]==optimum(table),
             "fixed-price composition mismatch")
        total_plans+=len(table)
    evidence.extend(check_controls(controls))
    counts=dict(boxes=16,coordinates=48,positive_actions=336,resource_cases=32,negative_arrangement_cells=14,
                correlated_states=2,price_states=2,resource_plans=total_plans)
    need(report["counts"]==counts,"producer counts mismatch")
    outside=deepcopy(representatives[0]["coordinates"][0]); outside["selected"]=encode(F(99))
    wrong_b=deepcopy(representatives[0]["coordinates"][0]); wrong_b["first_failure"]+=1
    false_flag=not actions[0]["proposed_universal"]
    wrong_controls=deepcopy(controls); wrong_controls["even"]["guaranteed_optimum"]=2
    rejections=[rejected(lambda:check_coordinate(expected[0][1][0],expected[0][2],outside),"outside-interval"),
                rejected(lambda:check_coordinate(expected[0][1][0],expected[0][2],wrong_b),"first-failure-exponent"),
                rejected(lambda:need(false_flag==(evidence[0]["analysis"]["supremum"]<=expected[0][2]),"false universal action flag"),"universal-flag"),
                rejected(lambda:check_controls(wrong_controls),"even-control-count")]
    forbidden={n:n in sys.modules for n in ("adaptive_adverse_sources","probe_common_adverse_sources",
               "audit_quantizer_error_envelopes","guarded_dyadic_profiles","dyadic_error_profiles")}
    need(not any(forbidden.values()),"independent auditor imported construction/previous oracle")
    oracle_data=dict(scalar_checks=scalar_evidence,actions=evidence)
    (directory/"oracle.json").write_text(json.dumps(encode(oracle_data),separators=(",",":"))+"\n")
    return dict(status="complete",revision=revision,counts=counts,corruptions_rejected=rejections,forbidden_imports=forbidden,
                oracle_records=len(evidence),oracle_scales=sum(len(r["analysis"]["scales"]) for r in evidence),
                oracle_branches=sum(len(s["branches"]) for r in evidence for s in r["analysis"]["scales"]),
                oracle_sha256=sha256((directory/"oracle.json").read_bytes()).hexdigest(),
                general_theorem_executed=False,novelty_claim=False,hardware_claim=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    directory=parser.parse_args().directory.resolve()
    directory.relative_to(ROOT/"results")
    result=dict(status="running")
    try:
        result=audit(directory)
    except Exception as error:
        result.update(status="failed",error_type=type(error).__name__,error=str(error))
        raise
    finally:
        (directory/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
