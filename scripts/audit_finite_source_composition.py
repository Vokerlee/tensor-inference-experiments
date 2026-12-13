"""Independent exact source-format and interval-grid composition audit."""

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

ROOT=Path(__file__).resolve().parents[1]
FILES=("scripts/probe_finite_source_composition.py","scripts/audit_finite_source_composition.py",
       "tests/test_finite_source_composition.py",".github/workflows/finite-source-composition.yml",
       "scripts/adaptive_adverse_sources.py","scripts/research_log_capsule.py")
SUBSETS=tuple(s for n in range(1,4) for s in combinations(range(3),n))


def need(condition,message):
    if not condition:
        raise ValueError(message)


def encode(value):
    if isinstance(value,F):
        return [value.numerator,value.denominator]
    if isinstance(value,dict):
        return {key:encode(item) for key,item in value.items()}
    if isinstance(value,(tuple,list)):
        return [encode(item) for item in value]
    return value


def fraction(pair):
    need(len(pair)==2 and all(type(x) is int for x in pair) and pair[1]>0,"invalid fraction")
    result=F(*pair)
    need(pair==[result.numerator,result.denominator],"noncanonical fraction")
    return result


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



def format_record(number,p):
    if not number:
        return dict(sign=0,significand=F(0),exponent=0,exact=True)
    magnitude=abs(number)
    binade=ceiling(magnitude)
    while power(binade)>magnitude:
        binade-=1
    unit=power(binade-p+1)
    m=magnitude/unit
    return dict(sign=1 if number>0 else -1,significand=m,exponent=binade-p+1,
                exact=m.denominator==1 and 2**(p-1)<=m<2**p)


def check_membership(number,p,data):
    expected=format_record(number,p)
    need(data==encode(expected),"false source-format membership")
    return expected


def adjacent(number,p):
    record=format_record(number,p)
    need(number>0 and record["exact"],"source neighbor query outside its domain")
    m,e=record["significand"],record["exponent"]
    lower=(m-1)*power(e) if m>2**(p-1) else (2**p-1)*power(e-1)
    upper=(m+1)*power(e) if m<2**p-1 else 2**(p-1)*power(e+1)
    return lower,upper


def enumerate_source(low,high,p):
    need(0<low<=high,"positive finite source interval required")
    first=ceiling(low)
    if power(first)>low:
        first-=1
    last=ceiling(high)
    if power(last)>high:
        last-=1
    values=[]; bins=[]
    for binade in range(first,last+1):
        unit=power(binade-p+1)
        lower=max(2**(p-1),-((-low)//unit))
        upper=min(2**p-1,high//unit)
        members=[m*unit for m in range(lower,upper+1)]
        values.extend(members)
        bins.append(dict(binade=binade,exponent=binade-p+1,first_significand=lower,
                         last_significand=upper,values=members))
    return sorted(set(values)),bins


def check_actual(values,q,data):
    expected=direct(values,q)
    need(data==encode(expected),"changed action encoding/error")
    return expected["error"]


def validate_model(row,p,q,a):
    step=power(a); threshold=q*step/2; anchor=(q+1)*step/2
    gap=power(format_record(threshold,p)["exponent"])
    need(gap==step*power(q.bit_length()-p-1),"source-resolution width law failed")
    d=step/2-gap
    identifier=f"p{p}/q{q}/a{a}"
    expected=dict(id=identifier,precision=p,q=q,step_exponent=a,step=step,threshold=threshold,
                  anchor=anchor,gap=gap,lower_tolerance=d,
                  intervals=((step/2,step/2),(threshold-gap,threshold+gap),(anchor,anchor)))
    for key,value in expected.items():
        need(row[key]==encode(value),"finite model binding changed: "+key)
    admitted,bins=enumerate_source(threshold-gap,threshold+gap,p)
    need(len(admitted)==3 and row["admissible"]==encode(admitted),"missing admitted source value")
    need(row["brackets"]==encode((adjacent(admitted[0],p)[0],adjacent(admitted[-1],p)[1])),"source brackets changed")
    need(row["subsets"]==encode(SUBSETS) and len(row["states"])==3,"source/subset inventory changed")
    all_values=(step/2,*admitted,anchor)
    need(len(row["source_records"])==len(all_values),"missing source normalization records")
    for record,x in zip(row["source_records"],all_values,strict=True):
        need(fraction(record["value"])==x,"source record value changed")
        check_membership(x,p,record["normalized"])
        need(record["neighbors"]==encode(adjacent(x,p)),"source neighbor proof changed")
    errors=[]
    for state,z in zip(row["states"],admitted,strict=True):
        source=(step/2,z,anchor)
        need(state["source"]==encode(source) and len(state["actual"])==7,"finite state binding changed")
        errors.append([check_actual(tuple(source[i] for i in subset),q,actual)
                       for subset,actual in zip(SUBSETS,state["actual"],strict=True)])
    expected.update(admitted=admitted,bins=bins,errors=errors)
    return expected


def tilings(start=0):
    if start==3:
        return [()]
    options=[(1,0)]+[(length,1) for length in range(1,min(2,3-start)+1)]
    return [((start,length,mode),)+tail for length,mode in options for tail in tilings(start+length)]


def table(flags):
    mapping=dict(zip(SUBSETS,flags,strict=True))
    return [dict(actions=plan,cost=len(plan),eligible=all(not mode or mapping[tuple(range(start,start+length))]
            for start,length,mode in plan)) for plan in tilings()]


def optimal(rows):
    return min(r["cost"] for r in rows if r["eligible"])


def validate_case(model,label,epsilon,query,witness,plans,analyses):
    identifier=model["id"]+"/"+label
    need((query["id"],query["model"],query["label"],fraction(query["epsilon"]))
         ==(identifier,model["id"],label,epsilon),"query binding changed")
    flags=[[error<=epsilon for error in row] for row in model["errors"]]
    possible=[any(row[i] for row in flags) for i in range(7)]
    guaranteed=[all(row[i] for row in flags) for i in range(7)]
    common=[i for i,row in enumerate(flags) if row==guaranteed]
    state_tables=[table(row) for row in flags]
    optima=[optimal(t) for t in state_tables]
    pp,gp=table(possible),table(guaranteed)
    need(query["state_flags"]==flags and query["possible"]==possible and query["guaranteed"]==guaranteed
         and query["common_adverse_states"]==common,"finite action/mask composition mismatch")
    need(query["state_optima"]==optima and query["finite_minimum"]==min(optima)
         and query["finite_maximum"]==max(optima) and query["possible_optimum"]==optimal(pp)
         and query["guaranteed_optimum"]==optimal(gp),"finite optimal count mismatch")
    step,d=model["step"],model["lower_tolerance"]
    inside=d<=epsilon<step/2
    need(bool(common)==(not inside),"finite common-mask transition failed")
    need(max(optima)==(2 if inside or epsilon==step/2 else 3),"finite gap-band count law failed")
    need(optimal(gp)==(3 if epsilon<step/2 else 2),"finite guaranteed count law failed")
    need(witness["case"]==identifier and witness["source_model"]=="continuous real interval","real source binding changed")
    source=tuple(map(fraction,witness["source"]))
    intervals=model["intervals"]
    need(len(source)==3 and all(low<=x<=high for x,(low,high) in zip(source,intervals,strict=True)),"real source outside original box")
    if inside:
        expected_z=model["threshold"]+(step/2-epsilon)/2
    elif label=="below":
        expected_z=model["admitted"][-1]
    else:
        expected_z=model["threshold"]
    need(source==(step/2,expected_z,model["anchor"]),"paired real witness changed")
    membership=check_membership(source[1],model["precision"],witness["middle_membership"])
    need(membership["exact"]==(not inside),"gap witness accidentally source-representable")
    need(witness["distances"]==encode([abs(source[1]-z) for z in model["admitted"]]),"source-distance ledger changed")
    real_errors=[check_actual(tuple(source[i] for i in subset),model["q"],actual)
                 for subset,actual in zip(SUBSETS,witness["actual"],strict=True)]
    real_flags=[error<=epsilon for error in real_errors]
    real_guaranteed=[analysis["supremum"]<=epsilon for analysis in analyses]
    need(witness["flags"]==real_flags==real_guaranteed,"real source does not realize the entire universal mask")
    real_table=table(real_flags)
    need(witness["optimum"]==optimal(real_table)==(3 if epsilon<step/2 else 2),"real worst count mismatch")
    expected_plans=dict(case=identifier,unit_price=1,states=state_tables,possible=pp,guaranteed=gp,real_witness=real_table)
    need(plans==encode(expected_plans),"complete plan evidence changed")
    return dict(case=identifier,finite_flags=flags,real_guaranteed=real_guaranteed,
                finite_common_adverse=common,finite_worst=max(optima),real_worst=optimal(real_table),inside_band=inside)


def bf16(word):
    need(type(word) is int and 0<=word<65536,"invalid BF16 word")
    raw_e,f=divmod(word&32767,128)
    need(0<raw_e<255,"example must use normal BF16")
    return (-1 if word&32768 else 1)*(128+f)*power(raw_e-134)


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
    need(set(report["files"])=={"sources.json","queries.json","witnesses.json","plans.json"},"producer inventory changed")
    for name,metadata in report["files"].items():
        raw=(directory/name).read_bytes()
        need(metadata==dict(bytes=len(raw),sha256=sha256(raw).hexdigest()),"table hash mismatch")
    need(report["claims"]==dict(novelty=False,general_theorem_executed=False,hardware_energy=False,hardware_cycles=False,
                                neural_quality=False,full_floating_domain_enumerated=False),"scope changed")
    sources,queries,witnesses,plans=[json.loads((directory/n).read_text()) for n in
        ("sources.json","queries.json","witnesses.json","plans.json")]
    expected=[(p,q,a) for p in (4,8,11,24) for q in (3,7,127) if q<2**p for a in (-8,0,8)]
    need(len(sources["models"])==len(expected)==33 and len(queries)==len(witnesses)==len(plans)==132,"missing frozen cases")
    descriptors=[]; analyses=[]; checks=[]
    for model,(p,q,a) in zip(sources["models"],expected,strict=True):
        descriptor=validate_model(model,p,q,a)
        descriptors.append(descriptor)
        model_analyses=[]
        for subset in SUBSETS:
            analysis=oracle(tuple(descriptor["intervals"][i] for i in subset),q)
            model_analyses.append(analysis)
            analyses.append(dict(model=descriptor["id"],subset=subset,analysis=analysis))
        step,gap,d=descriptor["step"],descriptor["gap"],descriptor["lower_tolerance"]
        epsilons=(("below",d-gap/4),("lower",d),("interior",(d+step/2)/2),("upper",step/2))
        offset=4*(len(descriptors)-1)
        for index,(label,epsilon) in enumerate(epsilons):
            checks.append(validate_case(descriptor,label,epsilon,queries[offset+index],witnesses[offset+index],plans[offset+index],model_analyses))
    example=sources["bf16_example"]
    need(example==dict(model="p8/q127/a0",case="p8/q127/a0/interior",middle_words=[0x427D,0x427E,0x427F],
                      brackets=[0x427C,0x4280],fixed_words=[0x3F00,0x4280]),"physical example binding changed")
    descriptor=next(d for d in descriptors if d["id"]==example["model"])
    need([bf16(w) for w in example["middle_words"]]==descriptor["admitted"],"BF16 example values mismatch")
    need([bf16(w) for w in example["fixed_words"]]==[descriptor["step"]/2,descriptor["anchor"]],"BF16 fixed values mismatch")
    need(bf16(example["brackets"][0])<descriptor["admitted"][0] and bf16(example["brackets"][1])>descriptor["admitted"][-1],"BF16 example brackets failed")
    counts=dict(models=33,admissible_states=99,numerical_actions=693,query_cases=132,finite_query_flags=2772,
                real_witnesses=132,plan_identities=len(tilings()),retained_plan_rows=sum(sum(len(t) for t in r["states"])+len(r["possible"])+len(r["guaranteed"])+len(r["real_witness"]) for r in plans))
    need(report["counts"]==counts and counts["plan_identities"]==12,"producer counts changed")
    missing=deepcopy(sources["models"][0]); missing["admissible"].pop(1)
    wrong_membership=deepcopy(witnesses[1]["middle_membership"]); wrong_membership["exact"]=True
    wrong_error=deepcopy(sources["models"][0]["states"][0]["actual"][0]); wrong_error["error"]=encode(fraction(wrong_error["error"])+1)
    wrong_query=deepcopy(queries[1]); wrong_witness=deepcopy(witnesses[1])
    wrong_query["finite_maximum"],wrong_witness["optimum"]=wrong_witness["optimum"],wrong_query["finite_maximum"]
    first=descriptors[0]
    first_analyses=[item["analysis"] for item in analyses[:7]]
    rejections=[rejected(lambda:validate_model(missing,*expected[0]),"missing-admissible-value"),
                rejected(lambda:check_membership(fraction(witnesses[1]["source"][1]),first["precision"],wrong_membership),"false-format-membership"),
                rejected(lambda:check_actual((first["step"]/2,),first["q"],wrong_error),"changed-action-error"),
                rejected(lambda:validate_case(first,"lower",first["lower_tolerance"],wrong_query,wrong_witness,plans[1],first_analyses),"swapped-resource-extrema")]
    forbidden={n:n in sys.modules for n in ("probe_finite_source_composition","adaptive_adverse_sources",
               "audit_common_adverse_sources","audit_quantizer_error_envelopes","guarded_dyadic_profiles")}
    need(not any(forbidden.values()),"auditor imported producer/old helper/oracle")
    evidence=dict(source_formats=[dict(model=d["id"],bins=d["bins"],admitted=d["admitted"]) for d in descriptors],
                  continuous_actions=analyses,query_checks=checks,corruptions_rejected=rejections)
    (directory/"oracle.json").write_text(json.dumps(encode(evidence),separators=(",",":"))+"\n")
    return dict(status="complete",revision=revision,counts=counts,corruptions_rejected=rejections,forbidden_imports=forbidden,
                oracle_records=len(analyses),oracle_scales=sum(len(r["analysis"]["scales"]) for r in analyses),
                oracle_branches=sum(len(s["branches"]) for r in analyses for s in r["analysis"]["scales"]),
                oracle_sha256=sha256((directory/"oracle.json").read_bytes()).hexdigest(),
                general_theorem_executed=False,novelty_claim=False,hardware_claim=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("directory",type=Path)
    directory=parser.parse_args().directory.resolve(); directory.relative_to(ROOT/"results")
    result=dict(status="running")
    try:
        result=audit(directory)
    except Exception as error:
        result.update(status="failed",error_type=type(error).__name__,error=str(error)); raise
    finally:
        (directory/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
